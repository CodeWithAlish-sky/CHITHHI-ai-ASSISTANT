"""Web interface. Run with:  streamlit run app.py"""
import hashlib
import hmac
import os

import streamlit as st

try:
    for k, v in st.secrets.items():
        if isinstance(v, str): os.environ[k] = v
except Exception:
    pass

from assistant import memory, rag
from assistant.agent import run_agent
from assistant.config import env
from assistant.llm import providers
from assistant.net import FORCE_OFFLINE, internet_up
from assistant.research import research
from assistant.ui import AVATARS, apply_theme, header, mood_for, widgets
from assistant.vision import ask_vision
from assistant.voice import GREETING, speak, strip_wake_word, transcribe

st.set_page_config(page_title="Chitthi", page_icon="💌")

# On Streamlit Community Cloud the keys come from "Secrets", not from .env
try:
    os.environ.update({k: v for k, v in st.secrets.items() if isinstance(v, str)})
except FileNotFoundError:
    pass  # running locally without a secrets file

# Set APP_PASSWORD before sharing a deployed app: visitors use your free quota
if password := env("APP_PASSWORD"):
    typed = st.text_input("Password", type="password")
    if not hmac.compare_digest(typed.encode(), password.encode()):
        st.stop()

state = st.session_state
FORCE_OFFLINE.set(False)

with st.sidebar:
    status_line = st.empty()
    offline_mode = st.toggle("📴 Offline mode", help="Uses only Ollama and your computer")
    live_talk = st.toggle("🎙️ Live talk", help="Record, press stop, and Chitthi replies aloud")
    mode = st.radio("Mode", ["Chat agent", "Deep research", "Coding helper"])
    language = st.selectbox("Reply language", ["Auto", "Hinglish", "Hindi", "English"])

    with st.expander("🎭 Personality and voice"):
        sassy = st.toggle("😏 Sassy mode")
        kids = st.toggle("🧒 Kids safe mode")
        voice_on = st.toggle("🔊 Speak answers", value=True)
        voice_style = st.selectbox("Voice", ["Cute child", "Normal"])

    with st.expander("♿ Accessibility and eco"):
        size = st.slider("Text size", 14, 28, 18)
        contrast = st.toggle("High contrast")
        easy = st.toggle("Easy language")
        calm = st.toggle("Stop animations")
        widgets_on = st.toggle("🧸 Movable widgets", value=True)
        eco = st.toggle("🌱 Eco mode", help="Short answers, no animation, no automatic voice")

    with st.expander("💬 Chats"):
        new_chat = st.text_input("New chat name", placeholder="Type and press Enter").strip()
        if new_chat and new_chat != state.get("last_new_chat"):
            state.last_new_chat = state.chat = new_chat
        names = memory.chats()
        if state.get("chat") and state.chat not in names:
            names.append(state.chat)
        chat = st.selectbox("Current chat", names, key="chat")
        if st.button("Clear this chat"):
            memory.clear_chat(chat)
            st.rerun()
        if saved := memory.history(limit=1000, chat=chat):
            st.download_button("⬇️ Download chat", file_name="chitthi-chat.txt",
                               data="\n\n".join(f"{m['role']}: {m['content']}" for m in saved))

    with st.expander("👤 About me"):
        profile = st.text_area("What should Chitthi remember about you?",
                               value=memory.get_setting("profile"), max_chars=600)
        if st.button("Save profile"):
            memory.set_setting("profile", profile)
            st.success("Saved")

    with st.expander("✅ To-do"):
        task_text = st.text_input("New task", placeholder="Type and press Enter")
        if task_text and task_text != state.get("last_task"):
            memory.add_task(task_text)
            state.last_task = task_text
        for task in memory.open_tasks():
            if st.checkbox(task, key=f"task-{task}"):
                memory.finish_task(task)
                st.rerun()

    with st.expander("📄 Documents"):
        files = st.file_uploader("Add files", type=["pdf", "docx", "xlsx", "csv", "txt", "md"],
                                 accept_multiple_files=True)
        add_clicked = bool(files) and st.button("Add documents")

    camera_on = st.toggle("📷 Camera")
    photo = st.camera_input("Show Chitthi something") if camera_on else None

    with st.expander("🔒 My data"):
        st.download_button("Backup", data=memory.backup(), file_name="chitthi-backup.json")
        old = st.file_uploader("Restore a backup", type=["json"])
        if old and st.button("Restore"):
            try:
                memory.restore(old.getvalue().decode("utf-8"))
                st.rerun()
            except (ValueError, KeyError, TypeError):
                st.error("This is not a Chitthi backup file.")
        sure = st.checkbox("I want to delete all my data")
        if st.button("Delete everything", disabled=not sure):
            memory.erase_everything()
            state.clear()
            st.rerun()

offline_now = offline_mode or not internet_up()
FORCE_OFFLINE.set(offline_now)
calm = calm or eco
apply_theme(size, contrast, calm)

if add_clicked:  # after the offline choice, so offline documents stay on this computer
    for f in files:
        try:
            count = rag.add_document(f.name, f.getvalue())
        except Exception as error:  # damaged or locked file
            st.sidebar.error(f"{f.name}: could not read ({type(error).__name__})")
            continue
        (st.sidebar.success if count else st.sidebar.warning)(f"{f.name}: {count} parts added")

active = providers()
status_line.markdown(("🔴 **Offline**" if offline_now else "🟢 **Online**")
                     + " · " + (" → ".join(p.name for p in active) or "no model"))
if not active:
    st.error("Offline mode needs Ollama: set OLLAMA_MODEL in .env and open Ollama." if offline_now
             else "No API key found. Copy .env.example to .env, add a key, then restart.")
    st.stop()

past_messages = memory.history(limit=50, chat=chat)
header(compact=bool(past_messages))

buddy = st.empty()  # the movable robot and widgets


def set_mood(mood: str) -> None:
    with buddy:
        widgets(mood, widgets_on, calm)


set_mood(mood_for(past_messages[-1]["content"]) if past_messages else "happy")


def bubble(role: str, number: int):
    """A chat message inside a named box, so CSS can place it left or right."""
    return st.container(key=f"msg-{role}-{number}").chat_message(role, avatar=AVATARS[role])


for number, message in enumerate(past_messages):
    bubble(message["role"], number).markdown(message["content"])

# Read aloud again and feedback for the last answer
if past_messages and past_messages[-1]["role"] == "assistant":
    last = past_messages[-1]["content"]
    one, two, three = st.columns(3)
    if one.button("🔈 Listen again") and (sound := speak(last, voice_style)):
        st.audio(sound[0], format=sound[1], autoplay=True)
    if two.button("👍 Good"):
        memory.add_feedback(last, True)
        st.toast("Thank you! 💜")
    if three.button("👎 Not good"):
        memory.add_feedback(last, False)
        st.toast("Sorry! Main aur achha karungi.")

suggestion = None
if not past_messages:
    topics = {"🔭 Space": "Explain black holes simply", "🧬 Science": "How does DNA work?",
              "🏛️ History": "Tell me about the Indus Valley Civilisation",
              "🐦 Birds": "How can I help birds in summer?", "🍲 Food": "Teach me an easy paneer recipe",
              "🌱 Nature": "Give me three easy ways to save water"}
    grid = st.columns(3)
    for number, (label, prompt) in enumerate(topics.items()):
        if grid[number % 3].button(label, key=f"topic-{number}", width="stretch"):
            suggestion = prompt

ideas = {"😂 Joke": "Tell me a clean, funny joke", "📖 Story": "Tell me a short sweet story",
         "🧠 Quiz": "Ask me one fun quiz question and wait for my answer",
         "🌤️ Weather": "What is the weather in Delhi?", "📰 News": "Search today's top AI news"}
for column, (label, prompt) in zip(st.columns(len(ideas)), ideas.items()):
    if column.button(label):
        suggestion = prompt


def listen(data: bytes) -> str:
    try:
        with st.spinner("Sun rahi hoon..."):
            return transcribe(data)
    except RuntimeError as error:
        st.error(str(error))
        return ""


question, image, spoken = suggestion, None, False
if live_talk:
    recording = st.audio_input("Speak, then press stop", sample_rate=16000)
    if recording:
        digest = hashlib.sha256(recording.getvalue()).hexdigest()
        if digest != state.get("last_audio"):  # answer each recording only once
            state.last_audio = digest
            question, spoken = listen(recording.getvalue()), True

sent = st.chat_input("Ask Chitthi, attach a photo, or tap the mic", accept_audio=True,
                     accept_file=True, file_type=["png", "jpg", "jpeg", "webp"])
if sent:
    question = sent.text
    if sent.audio:
        question, spoken = f"{sent.text} {listen(sent.audio.getvalue())}".strip(), True
    if sent.files:
        image = (sent.files[0].getvalue(), sent.files[0].type)
        question = question or "What is in this picture?"
if question and not image and photo:
    image = (photo.getvalue(), photo.type)

if state.pop("do_retry", False) and state.get("retry"):
    question, image, chat_of_retry = state.retry
    if chat_of_retry != chat:
        question = None
        st.info(f"Open the chat '{chat_of_retry}' to try again.")

if question:
    bubble("user", len(past_messages)).markdown(question + ("  \n📎 photo" if image else ""))
    past = memory.history(chat=chat)
    set_mood("thinking")
    called, request = strip_wake_word(question)
    styles = tuple(name for name, on in (("sassy", sassy), ("easy", easy), ("kids", kids),
                                         ("eco", eco), ("coding", mode == "Coding helper")) if on)
    with bubble("assistant", len(past_messages) + 1):
        try:
            box = st.container()
            live = st.empty()  # the answer appears here as it is written
            with box.status("Soch rahi hoon...") as status:
                if called and not request:
                    answer = GREETING  # only the name was said
                elif image:
                    answer, used = ask_vision(request, *image, language=language)
                    status.write(f"Answered by {used}")
                elif mode == "Deep research" and not offline_now:
                    answer = research(request, on_step=status.write)
                else:
                    answer, used = run_agent(
                        request, past, language=language, styles=styles,
                        profile=memory.get_setting("profile"),
                        on_text=lambda text: live.markdown(text + " ▌"),
                        on_tool=lambda n, a, r: status.write(f"🔧 {n} {a}"))
                    status.write(f"Answered by {used}")
                status.update(label="Ho gaya", state="complete")
            live.markdown(answer)
            memory.add_message("user", question, chat)
            memory.add_message("assistant", answer, chat)
            state.pop("retry", None)
            set_mood(mood_for(f"{question} {answer}"))
            if (spoken or (voice_on and not eco)) and (sound := speak(answer, voice_style)):
                st.audio(sound[0], format=sound[1], autoplay=True)
                st.caption(sound[2])
        except RuntimeError as error:
            state.retry = (question, image, chat)
            set_mood("sad")
            st.error(f"Oops, abhi jawab nahi mil paya. Internet ya Ollama check karein, "
                     f"phir dobara poochiye.\n\n{error}")
            st.button("🔁 Try again", on_click=lambda: state.update(do_retry=True))
