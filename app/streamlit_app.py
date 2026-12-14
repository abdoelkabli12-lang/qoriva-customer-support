from __future__ import annotations
import sys
from pathlib import Path
import streamlit as st
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.inference.vllm_inference import VLLMError, VLLMSettings, chat_completion, healthcheck

st.set_page_config(page_title="QORIVA Support", page_icon="💬", layout="centered")
if "messages" not in st.session_state: st.session_state.messages = []
with st.sidebar:
    st.header("QORIVA Support")
    settings = VLLMSettings(); available, status = healthcheck(settings)
    st.caption(f"vLLM: {'🟢' if available else '🔴'} {status}"); st.caption(f"Model: `{settings.model}`")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []; st.rerun()
st.title("How can we help?")
st.caption("Ask about orders, deliveries, payments, refunds, or your account.")
for message in st.session_state.messages:
    with st.chat_message(message["role"]): st.markdown(message["content"])
if prompt := st.chat_input("Type your customer-support question"):
    with st.chat_message("user"): st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("QORIVA is preparing an answer…"):
            try: reply = chat_completion(st.session_state.messages, prompt, settings=settings)
            except VLLMError as exc:
                reply = "I can’t reach the support model right now. Please try again in a moment."; st.error(str(exc))
        st.markdown(reply)
    st.session_state.messages.extend([{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}])
