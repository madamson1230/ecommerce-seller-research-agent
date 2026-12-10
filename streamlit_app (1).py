import re
from datetime import datetime

import streamlit as st
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from agent import DOCUMENT_TITLES, SYSTEM_PROMPT, graph

# Must be the first Streamlit command
st.set_page_config(
    page_title="E-commerce Research Advisor",
    layout="wide")

# Title map for source display (shared with agent.py so the names stay in sync)
title_map = DOCUMENT_TITLES

# CSS styling
st.markdown("""
<style>
    /* Main title styling */
    .main h1 {
        color: #146eb4;
        font-size: 3rem;
        font-weight: bold;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #232f3e;
        color: #f2f2f2;
    }

    /* Sidebar text */
    [data-testid="stSidebar"] * {
        color: #f2f2f2;
    }

    /* App background */
    .stApp {
        background-color: #ffffff;
    }
    
    /* Chat messages */
    .stChatMessage {
        background-color: #f2f2f2;
        border-radius: 10px;
        padding: 15px;
        color: #000000;
    }
    
    /* ALL buttons */
    .stButton > button,
    button[kind="secondary"],
    button[kind="primary"] {
        background-color: #ff9900 !important;
        color: #000000 !important;
        border-radius: 20px;
        padding: 10px 20px;
        border: none;
    }

    /* Hover state */
    .stButton > button:hover,
    button[kind="secondary"]:hover,
    button[kind="primary"]:hover {
        background-color: #e68a00 !important;
        color: #000000 !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("E-commerce Research Advisor")
st.markdown("*Evidence-backed marketplace strategy insights*")

# Sidebar
with st.sidebar:
    # Clear chat at the TOP
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    
    st.divider()
    
    st.header("Example Questions")
    st.caption("Click any question to start creating your perfect ecommerce business strategy!")
    
    examples = [
        "What are the benefits of FBA vs FBM?",
        "Compare Amazon and Etsy for handmade products",
        "What are the steps for Amazon Brand Registry?",
        "What are current Amazon storage fees?",
        "How should I optimize product listings for SEO?"
    ]
    
    for example in examples:
        if st.button(example, key=example):
            st.session_state.current_query = example
    
    st.divider()
    
    # Export chat button
    if "messages" in st.session_state and st.session_state.messages:
        chat_text = "\n\n".join([f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages])
        st.download_button(
            label="Export Chat",
            data=chat_text,
            file_name=f"chat_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime="text/plain",
            use_container_width=True
        )
        
        # Export sources button
        all_sources = set()
        for message in st.session_state.messages:
            if message["role"] == "assistant":
                all_sources.update(message.get("pdf_sources", []))
        
        if all_sources:
           # Apply title map for export
            sources_list = [title_map.get(s, s) for s in sorted(all_sources)]
            sources_text = "SOURCES USED IN THIS CONVERSATION:\n\n" + "\n".join(f"- {s}" for s in sources_list)
            st.download_button(
                label="Export Sources",
                data=sources_text,
                file_name=f"sources_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                mime="text/plain",
                use_container_width=True
            )
        
    st.divider()
    
    # Recent queries
    if "messages" in st.session_state and st.session_state.messages:
        st.header("Recent Queries")
        recent = [m["content"][:50] for m in st.session_state.messages if m["role"] == "user"][-5:]
        for q in recent:
            st.caption(f"• {q}...")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Two column layout
col1, col2 = st.columns([2, 1])

with col1:
    tab1, tab2 = st.tabs(["Chat", "Sources"])
    
    with tab1:
        # Container for scrollable chat history
        chat_container = st.container(height=500)
        
        with chat_container:
            # Display chat history
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
                    if "tools" in message:
                        st.caption(f"Used: {', '.join(message['tools'])}")
    
    with tab2:
        st.subheader("All Sources Referenced")
        
        if st.session_state.messages:
            all_pdf_sources = {}
            all_web_sources = {}
            
            for idx, message in enumerate(st.session_state.messages):
                if message["role"] == "assistant":
                    query_text = st.session_state.messages[idx-1]["content"][:50] if idx > 0 else ""

                    for source in message.get("pdf_sources", []):
                        all_pdf_sources.setdefault(source, []).append(query_text)

                    for source in message.get("web_sources", []):
                        all_web_sources.setdefault(source, []).append(query_text)

            # Display PDFs
            if all_pdf_sources:
                st.subheader("Document Sources")
                for source, queries in all_pdf_sources.items():
                    display_title = title_map.get(source, source)
                    with st.expander(f"{display_title}"):
                        st.write("**Used in queries:**")
                        for q in queries:
                            st.caption(f"• {q}...")
            
            # Display Web Sources
            if all_web_sources:
                st.subheader("Web Sources")
                for source, queries in all_web_sources.items():
                    with st.expander(f"{source[:60]}..."):
                        st.write("**Used in queries:**")
                        for q in queries:
                            st.caption(f"• {q}...")
            
            if not all_pdf_sources and not all_web_sources:
                st.info("No sources cited yet.")
        else:
            st.info("Ask a question to manage your ecommerce business!")
    
    # CHAT INPUT VISIBLE AT BOTTOM
    if "current_query" in st.session_state:
        query = st.session_state.current_query
        del st.session_state.current_query
    else:
        query = st.chat_input("Ask a question...")
    
    # Process query
    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        
        # Prepare messages
        messages = {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=query)
            ]
        }
        
        # Run agent
        with st.spinner("Researching..."):
            try:
                state = graph.invoke(
                    messages,
                    {"recursion_limit": 50}
                )
                answer = state["messages"][-1].content
                
                # Extract sources from the tool results (not from the answer text)
                pdf_sources_found = []
                web_sources_found = []
                for msg in state["messages"]:
                    if not isinstance(msg, ToolMessage):
                        continue
                    content_str = str(msg.content)
                    if msg.name == "search_corpus":
                        # Tags look like: [Source: Title (filename.pdf)]
                        for pdf in re.findall(r'\[Source:[^\]]*\(([^()]+\.pdf)\)\]', content_str):
                            if pdf not in pdf_sources_found:
                                pdf_sources_found.append(pdf)
                    elif msg.name == "search_web":
                        for url in re.findall(r'URL:\s*(https?://\S+)', content_str):
                            if url not in web_sources_found:
                                web_sources_found.append(url)

                # Append readable document titles to the answer
                if pdf_sources_found:
                    titles = [title_map.get(p, p) for p in pdf_sources_found]
                    answer += f"\n\nDocument sources: {'; '.join(titles)}"

                # Detect tools used
                tools_used = []
                for msg in state["messages"]:
                    if hasattr(msg, 'tool_calls') and msg.tool_calls:
                        for tool_call in msg.tool_calls:
                            tools_used.append(tool_call['name'])
            
            except Exception as e:
                st.error(f"Error: {str(e)}")
                st.stop()
        
        # Store message with tools info
        st.session_state.messages.append({
            "role": "assistant", 
            "content": answer,
            "tools": list(set(tools_used)),
            "pdf_sources": pdf_sources_found,
            "web_sources": web_sources_found,
        })
        st.rerun()

with col2:
    st.subheader("Quick Stats")
    
    if st.session_state.messages:
        total_queries = len([m for m in st.session_state.messages if m["role"] == "user"])
        st.metric("Total Queries", total_queries)
        
        corpus_count = sum(1 for m in st.session_state.messages if m.get("tools") and "search_corpus" in m["tools"])
        web_count = sum(1 for m in st.session_state.messages if m.get("tools") and "search_web" in m["tools"])
        
        st.metric("Corpus Searches", corpus_count)
        st.metric("Web Searches", web_count)
    
    st.divider()
    
    st.subheader("About")
    st.info("""
    **Sources Include:**
    - USPTO Trademark Docs
    - Amazon Seller Reports
    - E-commerce Platform Studies
    - Current Web Data
    """)
