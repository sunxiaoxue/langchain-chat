
import streamlit as st
import os
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.schema import AIMessage, HumanMessage


load_dotenv()

st.markdown("""
<style>
[data-testid="stHeader"] {
    display: none;
}
[data-testid="stToolbar"] {
    display: none;
}
</style>
""", unsafe_allow_html=True)

class Message(BaseModel):
    content: str
    role: str

model = ChatOpenAI(
    model_name ="glm-5.3-flash",
    temperature=0.001,
    api_key= os.getenv("OPENAI_API_KEY"),
    streaming= True
)

momery_key = "history"

prompt = ChatPromptTemplate.from_messages(
    [
        MessagesPlaceholder(variable_name=momery_key),
        ('human', '{input}')
    ]
)

if "messages" not in st.session_state:
    st.session_state.messages = []

# 把字典格式的聊天记录转换成 LangChain 可以识别的消息对象
def to_message_place_holder(messages):
    return [
        AIMessage(content=message['content']) if message['role'] == 'ai' else HumanMessage(content=message['content'])
        for message in messages
    ]

chain = {
    'input': lambda x: x['input'],
    'history': lambda x: to_message_place_holder(x['messages'])
} | prompt | model | StrOutputParser()

left, right = st.columns([0.7, 0.3])

with left:
    container = st.container()
    with container:
        welcome = st.empty()
        if not st.session_state.messages:
            with welcome.container(
                height=500,
                border=False,
                horizontal_alignment="center",
                vertical_alignment="center",
            ):
                st.markdown("### 欢迎使用聊天助手", text_alignment="center")
                st.markdown("在下方输入问题，开始对话。", text_alignment="center")
        for message in st.session_state.messages:
            with st.chat_message(message['role']):
                st.write(message['content'])

prompt = st.chat_input('你好，有什么可以帮助你的吗?')
if prompt:
    welcome.empty()
    st.session_state.messages.append(Message(content=prompt, role="human").model_dump())
    with container:
        with st.chat_message('human'):
            st.write(prompt)
        with container:
          #  resp = st.write_stream(chain.stream({'input': prompt, 'messages': st.session_state.messages}))
          #  st.session_state.messages.append(Message(content=resp, role="ai").model_dump())
            with st.chat_message("ai"):
                with st.spinner("AI 正在思考..."):
                    resp = st.write_stream(
                        chain.stream({
                            'input': prompt,
                            'messages': st.session_state.messages
                        })
                    )
                st.session_state.messages.append(Message(content=resp, role="ai").model_dump())
with right:
    if st.session_state.messages:
        st.json(st.session_state.messages)

       
