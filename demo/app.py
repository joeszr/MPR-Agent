"""RF Copilot demo UI.

Everything here talks to the API over HTTP. There is deliberately no rf_copilot import:
if a page cannot be built from the public endpoints, the API is incomplete, not the UI.

Run locally:

    set RF_API_URL=http://127.0.0.1:8000
    streamlit run demo/app.py
"""

import os
import time

import requests
import streamlit as st

API = os.environ.get('RF_API_URL', 'http://127.0.0.1:8000').rstrip('/')
TIMEOUT = 60
MODULATIONS = {4: 'QPSK', 16: '16QAM', 64: '64QAM', 256: '256QAM'}


class ApiError(RuntimeError):
    """The API answered with an error or could not be reached."""


def get(path: str, **params) -> dict:
    return _call('GET', path, params=params or None)


def post(path: str, payload: dict) -> dict:
    return _call('POST', path, json=payload)


def _call(method: str, path: str, **kwargs) -> dict:
    url = API + path
    try:
        response = requests.request(method, url, timeout=TIMEOUT, **kwargs)
    except requests.RequestException as exc:
        raise ApiError('无法连接 ' + url + '：' + str(exc)) from exc
    if response.status_code >= 400:
        raise ApiError(method + ' ' + path + ' 返回 ' + str(response.status_code)
                       + '：' + _detail(response))
    return response.json()


def _detail(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:200]
    if isinstance(body, dict):
        error = body.get('error')
        if isinstance(error, dict):
            return str(error.get('message') or error)
        return str(body.get('detail') or body)
    return str(body)[:200]


def meta() -> dict:
    try:
        return get('/v1/meta')
    except ApiError:
        return {'mode': 'unknown', 'model': None}


def show_mode() -> None:
    info = meta()
    mode = info.get('mode')
    if mode == 'mock':
        st.warning('演示模式：回答由脚本生成，不调用外部模型；'
                   '工具调用、检索和数值检查走的是真实代码；引用是检索到的文本块，未逐句核对。', icon='🎬')
    elif mode == 'live':
        st.success('live 模式：' + str(info.get('model')) + '（'
                   + str(info.get('unit_price_per_1m')) + ' 元／百万 token）', icon='🔌')
    else:
        st.info('无法读取部署模式：API 可能没有启动。', icon='❔')


def page_question() -> None:
    st.header('问答：带引用的规范回答')
    st.caption('回答里的每个数字都必须来自工具结果；没有证据时会明确说没有。')
    question = st.text_area('问题', value='256QAM 的 EVM 要求是什么？', height=90)
    if st.button('提问', type='primary'):
        payload = {'question': question}
        if st.session_state.get('session_id'):
            payload['session_id'] = st.session_state['session_id']
        try:
            body = post('/v1/questions', payload)
        except ApiError as exc:
            st.error(str(exc))
            return
        st.session_state['session_id'] = body['session_id']
        _render_answer(body)


def _render_answer(body: dict) -> None:
    answer = body.get('answer') or {}
    st.markdown('状态：**' + str(body.get('status')) + '**　session：'
                + str(body['session_id']))
    if body.get('status') == 'waiting':
        st.info('实验还在队列里。稍后用同一个 session 再问一次，我会接着查结果。')
    st.markdown(answer.get('text') or body.get('report') or '（没有回答）')
    citations = answer.get('citations') or []
    if citations:
        standard = all(item.get('kind') == 'standard' for item in citations)
        st.subheader('规范依据' if standard else '引用来源')
        if not standard:
            st.caption('含项目说明，不是 3GPP 原文；不能据此判断是否符合规范。')
        for item in citations:
            kind = {'standard': '规范原文', 'project_note': '项目说明'}.get(item.get('kind') or '', '来源未标注')
            label = '[' + str(item['chunk_id']) + '][' + kind + '] ' + str(item['document_id']) + ' ' \
                + str(item.get('clause') or '') + '（' + str(item['version']) + '）'
            with st.expander(label):
                st.write(item.get('quote') or '')
                if item.get('source_url'):
                    st.caption(item['source_url'])
    else:
        st.warning('这一轮没有可引用的证据，所以不给结论性的数值。')
    flags = body.get('flags') or []
    if flags:
        st.caption('被替换掉的、工具结果里找不到的数值：' + '、'.join(flags))
    for job_id in body.get('job_ids') or []:
        st.session_state.setdefault('job_ids', []).append(job_id)


def page_experiment() -> None:
    st.header('实验：提交并轮询')
    with st.form('submit'):
        left, right = st.columns(2)
        rb_start = left.number_input('RB 起点', min_value=0, max_value=272, value=0)
        rb_count = right.number_input('RB 数', min_value=1, max_value=273, value=1)
        mod_order = st.selectbox('调制方式', options=list(MODULATIONS),
                                 format_func=lambda value: MODULATIONS[value], index=3)
        seed = st.number_input('seed', min_value=0, max_value=1000000, value=42)
        trials = st.number_input('试验次数', min_value=1, max_value=3, value=1)
        submitted = st.form_submit_button('提交仿真', type='primary')
    if submitted:
        payload = {'configs': [{
            'waveform': 'cp', 'profile_id': 'fr1_100m_30k_legacy_v1',
            'rb_start': int(rb_start), 'rb_count': int(rb_count),
            'mod_order': int(mod_order), 'pa_model': 'HZW_HB',
            'seed': int(seed), 'trials': int(trials),
            'threshold_profile_id': 'legacy_cp_v1', 'engine_version': 'engine-v1'}]}
        try:
            body = post('/v1/experiments', payload)
        except ApiError as exc:
            st.error(str(exc))
            return
        st.session_state.setdefault('job_ids', []).append(body['job_id'])
        st.session_state['active_job'] = body['job_id']
        st.toast('已提交 ' + str(body['job_id']))

    job_id = st.session_state.get('active_job')
    if not job_id:
        return
    st.subheader('任务 ' + str(job_id))
    placeholder = st.empty()
    for _ in range(60):
        try:
            body = get('/v1/experiments/' + str(job_id))
        except ApiError as exc:
            placeholder.error(str(exc))
            return
        line = '状态：**' + str(body['status']) + '**'
        if body.get('error_code'):
            line += '　错误码：' + str(body['error_code'])
        placeholder.markdown(line)
        if body['status'] in ('succeeded', 'failed', 'timed_out'):
            st.json(body['result'], expanded=False)
            return
        time.sleep(2)
    st.info('轮询到这轮还没结束，稍后刷新页面再看。')


def page_compare() -> None:
    st.header('对比：两个实验的差异')
    st.caption('参数口径不一致时只列差异，不会跨口径做差值。')
    known = st.session_state.get('job_ids') or []
    first = st.text_input('实验 A 的 job_id', value=known[-2] if len(known) > 1 else '')
    second = st.text_input('实验 B 的 job_id', value=known[-1] if known else '')
    if not st.button('对比', type='primary'):
        return
    try:
        left = get('/v1/experiments/' + first.strip())
        right = get('/v1/experiments/' + second.strip())
    except ApiError as exc:
        st.error(str(exc))
        return
    st.dataframe(_comparison_rows(left, right), use_container_width=True, hide_index=True)
    st.markdown(_explain(left, right))


def _comparison_rows(left: dict, right: dict) -> list:
    rows = [{'项目': '状态', '实验 A': left['status'], '实验 B': right['status'], '差值': '—'},
            {'项目': 'job_id', '实验 A': left['id'], '实验 B': right['id'], '差值': '—'}]
    for result_left, result_right in zip(left.get('result') or [], right.get('result') or []):
        for key, metric in sorted(result_left.get('metrics', {}).items()):
            other = (result_right.get('metrics') or {}).get(key) or {}
            rows.append({'项目': str(key) + '（' + str(metric.get('unit')) + '）',
                         '实验 A': metric.get('value'), '实验 B': other.get('value'),
                         '差值': _delta(metric.get('value'), other.get('value'))})
            rows.append({'项目': str(key) + ' 裕量',
                         '实验 A': metric.get('margin'), '实验 B': other.get('margin'),
                         '差值': _delta(metric.get('margin'), other.get('margin'))})
    return rows


def _delta(first, second):
    if first is None or second is None:
        return None
    return round(first - second, 4)


def _explain(left: dict, right: dict) -> str:
    if left['status'] != 'succeeded' or right['status'] != 'succeeded':
        return '至少一个实验没有成功，先看状态和错误码，再谈差值。'
    first = (left.get('result') or [{}])[0].get('config', {})
    second = (right.get('result') or [{}])[0].get('config', {})
    changed = [str(key) + '：' + str(first.get(key)) + ' → ' + str(second.get(key))
               for key in ('rb_count', 'mod_order', 'seed') if first.get(key) != second.get(key)]
    if not changed:
        return '两个实验的参数完全相同，差值只反映随机种子以外的重复性。'
    return '参数差异：' + '；'.join(changed) + '。差值为「实验 A − 实验 B」。'


def main() -> None:
    st.set_page_config(page_title='RF Copilot 演示', page_icon='📶', layout='wide')
    st.title('RF Copilot')
    st.caption('射频仿真诊断：检索规范、提交仿真、对比结果')
    show_mode()
    st.session_state.setdefault('job_ids', [])
    page = st.sidebar.radio('页面', ['问答', '实验', '对比'])
    st.sidebar.caption('API：' + API)
    st.sidebar.caption('本会话已提交 ' + str(len(st.session_state['job_ids'])) + ' 个实验')
    {'问答': page_question, '实验': page_experiment, '对比': page_compare}[page]()


main()
