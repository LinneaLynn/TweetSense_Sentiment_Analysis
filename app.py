import hashlib
import io
import json
from pathlib import Path
import pandas as pd
import streamlit as st
from model_utils import LABELS, COLORS, MAX_CHARS, MAX_ROWS, MODEL_FILE, load_model, analyze

st.set_page_config(page_title='TweetSense | Phân tích cảm xúc', page_icon='💬', layout='wide')
ROOT = Path(__file__).resolve().parent
st.markdown('''<style>
.block-container {max-width: 1140px; padding-top: 2.2rem; padding-bottom: 2.5rem;}
.hero {background: linear-gradient(118deg,#102B43,#176A73); border-radius: 22px; padding: 28px 34px; color: #fff; margin-bottom: 1.4rem;}
.hero h1 {color:#fff; font-size:clamp(2rem,5vw,3rem); margin: 0; padding: 0; letter-spacing:-.035em;}
.hero p {color:#E1F3F2; margin:.4rem 0 0; max-width:720px; font-size:1rem; line-height:1.6;}
.eyebrow {font-size:.76rem; letter-spacing:.12em; font-weight:700; color:#ADE6DD;}
.result {border-radius:14px; padding:20px 24px; border:1px solid var(--accent); background:var(--panel); color:var(--accent); margin:.6rem 0;}
.result h2 {color:var(--accent); margin:0; padding:0; font-size:2rem;}
.result p {margin:.3rem 0 0;}
.stButton button, .stDownloadButton button {border-radius:10px; min-height:44px;}
[data-testid="stTextArea"] textarea {font-size:1rem; line-height:1.6;}
@media(max-width:640px) {.hero {padding:22px; border-radius:16px;} .block-container {padding-top:1.4rem;}}
</style>''', unsafe_allow_html=True)
st.markdown('''<div class="hero"><div class="eyebrow">KHOA HỌC DỮ LIỆU ỨNG DỤNG · TWITTER</div>
<h1>TweetSense</h1><p>Nhận diện chiều hướng cảm xúc trong tweet tiếng Anh bằng học máy. Ba nhóm cảm xúc, một quy trình phân tích minh bạch.</p></div>''', unsafe_allow_html=True)

@st.cache_resource(show_spinner='Đang nạp mô hình đã huấn luyện…')
def get_model(path, modified):
    return load_model(path)

if not MODEL_FILE.is_file():
    st.error('Chưa tìm thấy mô hình Twitter đã huấn luyện.')
    st.info('Giải nén TweetSense_model_tu_Colab.zip và đặt twitter_sentiment_3classes.joblib cùng thư mục với app.py. Sau đó khởi động lại ứng dụng.')
    st.stop()
try:
    model = get_model(str(MODEL_FILE), MODEL_FILE.stat().st_mtime_ns)
except Exception as exc:
    st.error('Không thể nạp mô hình. Hãy kiểm tra đúng file xuất từ Colab và phiên bản thư viện.')
    with st.expander('Chi tiết kỹ thuật'):
        st.code(str(exc))
    st.stop()

EXAMPLES = {'Tích cực': 'I really enjoyed the event and had a wonderful time.',
            'Trung lập': 'The meeting starts at nine tomorrow.',
            'Tiêu cực': 'I am disappointed with the service today.'}
if 'tweet' not in st.session_state:
    st.session_state.tweet = ''
if 'single_result' not in st.session_state:
    st.session_state.single_result = None

def reset_result():
    st.session_state.single_result = None

def set_example(text):
    st.session_state.tweet = text
    reset_result()

with st.sidebar:
    st.header('TweetSense')
    st.success('Mô hình đã sẵn sàng')
    st.caption('TF-IDF + Linear SVM · 3 lớp')
    st.markdown('**Hướng dẫn**\n\n1. Nhập một tweet tiếng Anh hoặc tải CSV.\n2. Bấm phân tích.\n3. Đọc kết quả và lưu nếu cần.')
    st.divider()
    st.caption('Phân loại cảm xúc, không xác định nội dung phân biệt đối xử. Không tự động thu thập tweet từ X/Twitter.')
    st.caption('Ứng dụng học thuật · Không lưu lịch sử dự đoán vào tệp hay cơ sở dữ liệu.')

single, batch, about = st.tabs(['Phân tích một tweet', 'Phân tích hàng loạt', 'Về mô hình'])

def safe_csv_batch(df):
    safe = df.copy()
    for c in safe.columns:
        safe[c] = safe[c].map(lambda x: "'" + x if isinstance(x, str) and x.lstrip().startswith(('=', '+', '-', '@')) else x)
    return safe.to_csv(index=False).encode('utf-8-sig')


with single:
    left, right = st.columns([1.12, 1], gap='large')
    with left:
        st.subheader('01 · Nhập nội dung')
        st.caption('Nhập văn bản tiếng Anh. Hoặc chọn một câu mẫu tự tạo để trải nghiệm.')
        cols = st.columns(3)
        for col, (name, text) in zip(cols, EXAMPLES.items()):
            col.button(name, key='example_'+name, on_click=set_example, args=(text,), use_container_width=True)
        tweet = st.text_area('Nội dung tweet', key='tweet', height=180, max_chars=MAX_CHARS,
            placeholder='Ví dụ: I really enjoyed the event…', on_change=reset_result)
        st.caption(f'{len(tweet):,} / {MAX_CHARS:,} ký tự · Tiếng Anh')
        a, b = st.columns([3, 1])
        if a.button('Phân tích cảm xúc', type='primary', use_container_width=True, disabled=not tweet.strip()):
            try:
                with st.spinner('Đang phân tích…'):
                    st.session_state.single_result = (tweet, analyze(model, [tweet])[0])
            except Exception:
                reset_result()
                st.error('Phân tích thất bại. Hãy thử lại hoặc kiểm tra mô hình.')
        b.button('Xóa', use_container_width=True, on_click=set_example, args=('',))
    with right:
        st.subheader('02 · Kết quả')
        saved = st.session_state.single_result
        if saved is None or saved[0] != tweet:
            with st.container(border=True):
                st.markdown('**Sẵn sàng phân tích**')
                st.write('Kết quả sẽ xuất hiện tại đây sau khi bạn bấm nút phân tích.')
                st.caption('Ba nhãn có thể nhận được: tiêu cực, trung lập và tích cực.')
        else:
            row = saved[1]
            if row['Nhãn'] is None:
                st.warning(row['Trạng thái'] + '. Hãy nhập lại văn bản tiếng Anh có từ ngữ phù hợp với mô hình.')
            else:
                label = row['Nhãn']
                panel = {-1:'#FCEEF0',0:'#EDF1F7',1:'#E5F6F0'}[label]
                st.markdown(f'<div class="result" style="--accent:{COLORS[label]};--panel:{panel}"><p>NHÃN DỰ ĐOÁN · {label:+d}</p><h2>{LABELS[label]}</h2><p>Kết quả từ Linear SVM đã huấn luyện.</p></div>'.replace('· +0','· 0'), unsafe_allow_html=True)
                with st.expander('Xem điểm quyết định của mô hình'):
                    scores = pd.DataFrame({'Cảm xúc': [LABELS[c] for c in row['scores']], 'Điểm SVM': list(row['scores'].values())})
                    st.dataframe(scores, hide_index=True, use_container_width=True, column_config={'Điểm SVM': st.column_config.NumberColumn(format='%.4f')})
                    st.caption('Điểm quyết định có thể âm hoặc dương. Đây không phải xác suất hay phần trăm độ tin cậy.')
                out = pd.DataFrame([{'tweet': tweet, 'label': label, 'sentiment': LABELS[label]}])
                st.download_button('Tải kết quả CSV', safe_csv_batch(out), 'tweetsense_single.csv', 'text/csv', use_container_width=True)
        st.caption('Kết quả có thể sai khi gặp mỉa mai, tiếng lóng, ngữ cảnh mới hoặc văn bản chưa được tiền xử lý giống dữ liệu huấn luyện.')


with batch:
    st.subheader('Phân tích nhiều tweet từ tệp CSV')
    st.caption(f'Tối đa {MAX_ROWS:,} dòng, {MAX_CHARS:,} ký tự mỗi tweet và 5 MB mỗi tệp. CSV mã hóa UTF-8.')   
st.download_button(
    'Tải CSV mẫu',
    (ROOT / 'tweets_mau_30.csv').read_bytes(),
    'tweets_mau_30.csv',
    'text/csv')
    uploaded = st.file_uploader('Chọn tệp CSV', type=['csv'], key='batch_file')
    if uploaded is not None:
        data = uploaded.getvalue()
        if len(data) > 5*1024*1024:
            st.error('Tệp vượt quá 5 MB.')
        else:
            try:
                df = pd.read_csv(io.BytesIO(data), encoding='utf-8-sig', dtype=str, keep_default_na=False, nrows=MAX_ROWS+1)
                if df.empty: raise ValueError('Tệp không có dòng dữ liệu.')
                if len(df)>MAX_ROWS: raise ValueError(f'Tệp vượt quá {MAX_ROWS:,} dòng.')
            except Exception as exc:
                st.error('Không đọc được CSV: '+str(exc))
            else:
                default = next((df.columns.get_loc(c) for c in ['clean_text','tweet','text'] if c in df.columns),0)
                column = st.selectbox('Chọn cột chứa nội dung tweet', list(df.columns), index=int(default))
                st.dataframe(df.head(5), hide_index=True, use_container_width=True)
                fingerprint = (hashlib.sha256(data).hexdigest(), column, MODEL_FILE.stat().st_mtime_ns)
                if st.button('Phân tích toàn bộ tệp', type='primary', key='run_batch'):
                    try:
                        with st.spinner('Đang phân tích các tweet…'):
                            rows = analyze(model, df[column].tolist())
                            result = pd.DataFrame({'STT': range(1,len(df)+1), 'Tweet': df[column],
                                'Nhãn': pd.array([r['Nhãn'] for r in rows],dtype='Int64'), 'Cảm xúc': [r['Cảm xúc'] for r in rows],
                                'Trạng thái': [r['Trạng thái'] for r in rows]})
                            st.session_state.batch_result = (fingerprint,result)
                    except Exception:
                        st.session_state.pop('batch_result',None)
                        st.error('Không thể phân tích tệp. Hãy kiểm tra dữ liệu và thử lại.')
                saved_batch = st.session_state.get('batch_result')
                if saved_batch and saved_batch[0] == fingerprint:
                    result = saved_batch[1]
                    valid = result[result['Trạng thái']=='Đã phân tích']
                    m1,m2,m3 = st.columns(3)
                    m1.metric('Tổng số dòng',len(result)); m2.metric('Đã phân tích',len(valid)); m3.metric('Chưa phân loại',len(result)-len(valid))
                    counts = valid['Cảm xúc'].value_counts().reindex(list(LABELS.values()),fill_value=0)
                    if len(valid):
                        st.subheader('Phân bố nhãn dự đoán')
                        chart, legend = st.columns([2,1])
                        with chart:
                            st.bar_chart(counts.rename('Số tweet'))
                        with legend:
                            for label,name in LABELS.items():
                                st.metric(name, f'{counts[name]:,}', f'{counts[name]/len(valid):.1%} số tweet đã phân tích', delta_color='off')
                    st.caption('Tỷ lệ tính trên các dòng đã phân tích; không phải Accuracy.')
                    st.dataframe(result,hide_index=True,use_container_width=True)
                    st.download_button('Tải toàn bộ kết quả CSV',safe_csv_batch(result),'tweetsense_batch.csv','text/csv',type='primary')

with about:
    st.subheader('Mô hình được sử dụng')
    clf = model.named_steps['classifier']; vec = model.named_steps['tfidf']
    c1,c2,c3=st.columns(3)
    c1.metric('Thuật toán','Linear SVM'); c2.metric('Số lớp',len(model.classes_)); c3.metric('C',str(clf.C))
    st.write(f'TF-IDF · n-gram {vec.ngram_range} · {len(vec.vocabulary_):,} đặc trưng đã học.')
    meta_path=ROOT/'model_metadata.json'
    if meta_path.is_file():
        try:
            meta=json.loads(meta_path.read_text(encoding='utf-8'))
            if meta['model_sha256'] != hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest():
                raise ValueError('Metadata không khớp mô hình.')
            st.markdown('**Hiệu quả trên tập Test ở Câu 3**')
            x,y,z=st.columns(3)
            x.metric('Accuracy',f"{meta['test_metrics']['Accuracy']:.2%}")
            y.metric('F1-macro',f"{meta['test_metrics']['F1_macro']:.2%}")
            z.metric('Số tweet Test',f"{meta['test_size']:,}")
            st.caption('Chỉ số được xuất từ notebook, không tính lại trên dữ liệu người dùng.')
        except Exception:
            st.warning('Không đọc được metadata tương ứng. Không hiển thị chỉ số Test.')
    else:
        st.caption('Có thể bổ sung model_metadata.json xuất từ Colab để hiển thị chỉ số Test chính thức của mô hình.')
    st.markdown('**Quy trình**')
    st.write('Văn bản → kiểm tra đầu vào → TF-IDF đã huấn luyện → Linear SVM → nhãn cảm xúc.')
    st.markdown('**Nguồn dữ liệu**')
    st.markdown('[Twitter and Reddit Sentimental Analysis Dataset — Kaggle](https://www.kaggle.com/datasets/cosmos98/twitter-and-reddit-sentimental-analysis-dataset?select=Twitter_Data.csv) · Chỉ Twitter được dùng để huấn luyện.')
    st.markdown('**Phạm vi và giới hạn**')
    st.write('Ba nhãn -1, 0, 1 biểu thị cảm xúc, không phải nhãn phản cảm hay phân biệt đối xử. Dữ liệu huấn luyện đã tiền xử lý; tweet mới có thể khác phân bố hoặc cách viết. Mô hình không được đánh giá cho tiếng Việt; giao diện không tự kiểm chứng ngôn ngữ. Không dùng kết quả để tự động kiểm duyệt hoặc kết luận về cá nhân.')
    st.caption('Câu 4 · Ứng dụng minh họa phục vụ học tập.')
