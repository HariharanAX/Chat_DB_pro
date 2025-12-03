import streamlit as st
from pathlib import Path
from langchain_community.agent_toolkits.sql.base import create_sql_agent
from langchain_community.utilities import SQLDatabase
from langchain.agents.agent_types import AgentType
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from sqlalchemy import create_engine
from langchain_groq import ChatGroq

st.set_page_config(page_title="LangChain: Chat with SQL DB", page_icon="🦜")
st.title("🦜 LangChain: Chat with SQL DB")

POSTGRESQL="USE_POSTGRESQL"

radio_opt=["Connect to your PostgreSQL Database"]

selected_opt=st.sidebar.radio(label="Choose the DB which you want to chat",options=radio_opt)

if radio_opt.index(selected_opt)==0:
    db_uri=POSTGRESQL
    postgres_host=st.sidebar.text_input("PostgreSQL Host", value="localhost")
    postgres_port=st.sidebar.text_input("PostgreSQL Port", value="5432")
    postgres_user=st.sidebar.text_input("PostgreSQL User")
    postgres_password=st.sidebar.text_input("PostgreSQL password",type="password")
    postgres_db=st.sidebar.text_input("PostgreSQL database")

api_key=st.sidebar.text_input(label="GRoq API Key",type="password")

if not db_uri:
    st.info("Please enter the database information and uri")

if not api_key:
    st.info("Please add the groq api key")

## LLM model
llm=ChatGroq(groq_api_key=api_key,model_name="meta-llama/llama-4-scout-17b-16e-instruct",streaming=True)

@st.cache_resource(ttl="2h")
def configure_db(db_uri,postgres_host=None,postgres_port=None,postgres_user=None,postgres_password=None,postgres_db=None):
    if db_uri==POSTGRESQL:
        if not (postgres_host and postgres_port and postgres_user and postgres_password and postgres_db):
            st.error("Please provide all PostgreSQL connection details.")
            st.stop()
        connection_string = f"postgresql://{postgres_user}:{postgres_password}@{postgres_host}:{postgres_port}/{postgres_db}"
        return SQLDatabase(create_engine(connection_string))   
    
db=configure_db(db_uri,postgres_host,postgres_port,postgres_user,postgres_password,postgres_db)

## toolkit
toolkit=SQLDatabaseToolkit(db=db,llm=llm)

agent=create_sql_agent(
    llm=llm,
    toolkit=toolkit,
    verbose=True,
    agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    handle_parsing_errors=True
)

if "messages" not in st.session_state or st.sidebar.button("Clear message history"):
    st.session_state["messages"] = [{"role": "assistant", "content": "How can I help you?"}]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

user_query=st.chat_input(placeholder="Ask anything from the database")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    st.chat_message("user").write(user_query)

    with st.chat_message("assistant"):
        streamlit_callback=StreamlitCallbackHandler(st.container())
        try:
            response=agent.run(user_query,callbacks=[streamlit_callback])
        except Exception:
            try:
                response=llm.invoke(user_query).content
            except Exception as e:
                response=f"Error: {e}"
        st.session_state.messages.append({"role":"assistant","content":response})
        st.write(response)

        


