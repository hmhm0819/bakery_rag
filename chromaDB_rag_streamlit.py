import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI

st.set_page_config(
    page_title="베이커리 위생관리 챗봇",
    page_icon="🥐"
)

st.title("🥐 베이커리 위생관리 챗봇")
st.caption("RAG 기반 식품 위생 및 안전관리 안내 서비스")

@st.cache_resource
def load_resources():
    model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    db = chromadb.PersistentClient(path="./mychroma")
    collection = db.get_collection("bakery")

    return model, collection

model, collection = load_resources()

client = OpenAI(
    api_key=st.secrets["API_KEY"],
    base_url=st.secrets["BASE_URL"]
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("위생관리에 대해 질문해 주세요.")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    query_embedding = model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(3, collection.count())
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    context = "\n\n".join(
        f"[{meta['page']}페이지]\n{doc}"
        for doc, meta in zip(documents, metadatas)
    )

    prompt = f"""
    다음 베이커리 위생관리 매뉴얼을 참고하여
    사용자의 질문에 답변하세요.

    반드시 제공된 문서를 근거로 답변하고,
    참고한 페이지 번호를 표시하세요.
    문서에 답변할 근거가 없다면
    매뉴얼에 해당 내용이 없다고 답변하세요.

    [참고 문서]
    {context}

    [질문]
    {question}
    """

    with st.chat_message("assistant"):
        with st.spinner("답변을 생성하고 있습니다..."):
            response = client.chat.completions.create(
                model=st.secrets["MODEL"],
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )

            answer = response.choices[0].message.content
            st.markdown(answer)

        with st.expander("검색된 참고 문서"):
            st.write(context)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })