import streamlit as st
import requests
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
import os
from dotenv import load_dotenv
from config.settings import APP_TITLE, LOGO_PATH, APP_URL

# ========================= Load vectorstore ===========================
load_dotenv()

save_path = "Acidizing_faiss_index"
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large", 
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_API_BASE", "https://api.avalai.ir/v1")
)

def load_faiss_index(save_path: str = "faiss_index"):
    vectorstore = FAISS.load_local(save_path, embeddings, allow_dangerous_deserialization=True)
    return vectorstore

faiss_vectorstore = load_faiss_index(save_path)

st.set_page_config(
    page_title=APP_TITLE,
    layout="centered",  
    initial_sidebar_state="collapsed"
)

# ========================= CSS مخصوص موبایل ===========================
st.markdown("""
<style>
    /* تنظیمات عمومی برای موبایل */
    @media (max-width: 768px) {
        .main > div {
            padding: 0.5rem !important;
        }
        
        .stButton > button {
            width: 100% !important;
            padding: 12px !important;
            font-size: 16px !important;
            margin: 5px 0 !important;
        }
        
        .stTextInput > div > div > input,
        .stNumberInput > div > div > input,
        .stSelectbox > div > div > select {
            font-size: 16px !important;
            padding: 12px !important;
        }
        
        .block-container {
            padding-top: 1rem !important;
            padding-bottom: 1rem !important;
            max-width: 100% !important;
        }
        
        h1 {
            font-size: 1.5rem !important;
            text-align: center !important;
        }
        
        h2 {
            font-size: 1.2rem !important;
        }
        
        h3 {
            font-size: 1.1rem !important;
        }
        
        /* بهبود نمایش متن‌ها */
        .stMarkdown {
            font-size: 14px !important;
        }
        
        /* بهبود نمایش تصویر */
        .stImage > img {
            max-width: 150px !important;
            margin: 0 auto !important;
            display: block !important;
        }
    }
    
    /* تنظیمات RTL و فونت */
    body {
        direction: rtl !important;
        text-align: right !important;
        font-family: "Vazir", "Tahoma", sans-serif !important;
    }
    
    /* بهبود نمایش دکمه Clear */
    .stSidebar .stButton > button {
        background-color: #ff4b4b !important;
        color: white !important;
        border: none !important;
    }
    
    /* بهبود نمایش اسپینر */
    .stSpinner > div {
        text-align: center !important;
    }
    
    /* بهبود نمایش متن‌های آبی */
    div[style*="color: blue"] {
        font-size: 14px !important;
        line-height: 1.4 !important;
        margin: 8px 0 !important;
    }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### تنظیمات 📱")
    
    sk = st.number_input(
        "تعداد متن استخراج شده:",
        min_value=3,
        max_value=10, 
        value=3,
        help="تعداد متون مشابه برای جستجو"
    )
    
    MAX_HISTORY = st.number_input(
        "تعداد چت ذخیره شده:",
        min_value=3,
        max_value=15,
        value=6,
        help="تعداد پیام‌های ذخیره شده در تاریخچه"
    )
    
    chain_typ = st.selectbox(
        "استراتژی ترکیب اسناد:",
        ("stuff", "refine"),
        help="روش ترکیب اسناد برای تولید پاسخ"
    )
    
    st.markdown("---")
    st.markdown("### تهیه کننده: مجید مظلومی")
    st.markdown("### اداره آموزش و تجهیز نیروی انسانی شرکت ملی حفاری ایران")
    st.markdown("""
    <div style='font-size: 14px; color: #666;'>
    مرجع مطالب این چت بات فقط بخش اسیدکاری مجموعه مقررات کاری شرکت ملی حفاری ایران (NIDC Policy) است.
    </div>
    """, unsafe_allow_html=True)
    
    if st.button("🗑️ پاک کردن تاریخچه", use_container_width=True):
        if "messages" in st.session_state:
            del st.session_state["messages"]
        st.rerun()


col1, col2 = st.columns([1, 3])
with col1:
    st.image(LOGO_PATH, use_container_width=True)
with col2:
    st.title(APP_TITLE)

st.markdown("#### 🤖 چت‌بات متخصص اسیدکاری حفاری")
st.markdown("##### شما می‌توانید سوال در زمینه <span style='color:red'>اسیدکاری حفاری</span> بپرسید", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state["messages"] = []

if "user_input" not in st.session_state:
    st.session_state.user_input = ""

faiss_retriever = faiss_vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": sk})

llm = ChatOpenAI(
    model="gpt-4o-mini",
    base_url=os.getenv("OPENAI_API_BASE", "https://api.avalai.ir/v1"),
    api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=faiss_retriever,
    chain_type=chain_typ,
    return_source_documents=True
)

# ورودی چت
query = st.chat_input("👤 سوال خود را در مورد اسیدکاری بپرسید...")
st.session_state.user_input = query

if query:
    enhanced_query = f"""
    {query}
    شما به عنوان یک مشاور متخصص در اسید کاری چاه های نفت و گاز هستید.
    پاسخ را بر اساس منابع در دسترس آماده می کنید.
    در صورتی که پاسخ سوال در منابع وجود نداشت. پاسخ را خودت آماده کن. ولی بگویید که پاسخ در منابع موجود نیست و پاسخ از از منابع خارجی دیگری آماده شده است.
    لطفاً پاسخ را کامل و جامع از اسناد استخراج شده تهیه کنید و به منبع وفادار باشید.
    پاسخ ارائه شده اطلاعات کاملتری را نسبت به سوال مطرح شده ارائه کند و مطالبی که در اطراف موضوع اصلی وجود دارد را هم شامل بشود.
    فقط از اطلاعات موجود در اسناد استفاده کنید.
    """

if st.session_state.user_input:
    st.session_state.messages.append({"role": "user", "content": st.session_state.user_input})

    messages = st.session_state.messages
    if len(messages) > MAX_HISTORY:
        st.session_state.messages = st.session_state.messages[-MAX_HISTORY:]
        messages = st.session_state.messages

    with st.spinner("🔍 در حال جستجو و تولید پاسخ..."):
        try:
            docs = faiss_vectorstore.similarity_search(enhanced_query, k=sk)
            result = qa_chain.invoke({"query": enhanced_query})  

            output_text = ""
            for doc in result["source_documents"]:
                output_text += f"بخش: {doc.metadata['header']} - عنوان بخش: {doc.metadata['section_title'][:100]} - فصل: {doc.metadata['main_no']} - عنوان فصل: {doc.metadata['main_title']}\n\n"
            
            docs_list = []
            for doc in docs:
                doc_item = {
                    'metadata': f"بخش: {doc.metadata['header']} - فصل: {doc.metadata['main_no']} - عنوان فصل: {doc.metadata['main_title']}",
                    'content': doc.page_content
                }
                docs_list.append(doc_item)

            st.session_state["messages"].append({
                "role": "assistant", 
                "content": result['result'], 
                "documents_list": docs_list,
                "metadata": output_text.strip()
            })
                
        except requests.exceptions.RequestException as e:
            st.error(f"⛔ خطای ارتباط با سرور: {e}")
        except Exception as e:
            st.error(f"⛔ خطای داخلی در برنامه: {e}")

# ================ Chat history ==================
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.container():
            st.markdown(f"""
            <div style='background-color: #f0f2f6; padding: 12px; border-radius: 10px; margin: 8px 0; border-right: 4px solid #4CAF50;'>
                <strong>🧍‍♂️ شما:</strong> {msg['content']}
            </div>
            """, unsafe_allow_html=True)
            
    elif msg["role"] == "assistant":
        with st.container():
            st.markdown(f"""
            <div style='background-color: #e8f4fd; padding: 12px; border-radius: 10px; margin: 8px 0; border-right: 4px solid #2196F3;'>
                <strong>🤖 مشاور:</strong><br>{msg['content']}
            </div>
            """, unsafe_allow_html=True)
    
        if "documents_list" in msg and msg["documents_list"]:
            with st.expander("📚 متن‌های مرتبط", expanded=False):
                for doc_item in msg["documents_list"]:
                    st.markdown(f"**{doc_item['metadata']}**")
                    st.markdown(f"""
                    <div style='background-color: #fff0f0; padding: 10px; border-radius: 5px; border-right: 3px solid #ff4b4b; margin: 5px 0; font-size: 14px;'>
                        {doc_item['content']}
                    </div>
                    """, unsafe_allow_html=True)
                    st.markdown("---")
    
        if "metadata" in msg and msg["metadata"]:
            with st.expander("📜 پیشنهاد عناوین برای جستجو", expanded=False):
                st.write(msg['metadata'])

st.markdown("---")
if st.button("🗑️ پاک کردن کل تاریخچه گفتگو", use_container_width=True):
    if "messages" in st.session_state:
        del st.session_state["messages"]
    st.rerun()