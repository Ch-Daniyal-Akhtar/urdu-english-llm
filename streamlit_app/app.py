"""
Bilingual (Urdu-English) chat application for Qwen2.5-0.5B.

Streamlit app that runs locally and on Hugging Face Spaces.

Model loading order:
  1. MODEL_ID env var       -> merged model repo/folder (recommended)
  2. ../model_registry/final_bilingual      -> local merged CPT+SFT model (auto-detected)
  3. ADAPTER_ID env var     -> BASE_MODEL + LoRA adapter (merge at load time)
  4. fallback               -> Qwen/Qwen2.5-0.5B-Instruct (clearly labeled)

Environment variables:
  MODEL_ID           Merged model repo id or local folder
  ADAPTER_ID         LoRA adapter repo id or local folder
  BASE_MODEL         Base model for ADAPTER_ID (default: Qwen/Qwen2.5-0.5B)
  FALLBACK_MODEL     Model used when MODEL_ID/ADAPTER_ID are not set or fail
  MAX_HISTORY_TURNS  Number of previous user/assistant pairs kept (default: 4)
"""

import html
import json
import logging
import os
import time

import streamlit as st

SYSTEM_PROMPT_DEFAULT = (
    "You are a helpful bilingual assistant. Reply in the same language the user writes in: "
    "Urdu if the user writes in Urdu, English if the user writes in English."
)

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL_MERGED_DIR = os.path.normpath(os.path.join(HERE, "..", "model_registry", "final_bilingual"))
LOGGER = logging.getLogger(__name__)

BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-0.5B").strip()
ADAPTER_ID = os.getenv("ADAPTER_ID", "").strip()
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "Qwen/Qwen2.5-0.5B-Instruct").strip()
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "4") or "4")

PALETTE = ["#28715b", "#b75a3f", "#736fa4", "#416d83"]

PRESETS = {
    "Deterministic": {"temperature": 0.0, "top_p": 1.0, "repetition_penalty": 1.05},
    "Balanced": {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15},
    "Creative": {"temperature": 1.0, "top_p": 0.95, "repetition_penalty": 1.10},
}

DEFAULT_EXAMPLES = [
    {
        "label": "Urdu QA: capital of Pakistan",
        "label_ur": "پاکستان کا دارالحکومت",
        "category": "QA",
        "language": "Urdu",
        "prompt": "پاکستان کا دارالحکومت کیا ہے؟ مختصر جواب دیں۔",
    },
    {
        "label": "English QA: capital of Pakistan",
        "category": "QA",
        "language": "English",
        "prompt": "What is the capital of Pakistan? Answer in one sentence.",
    },
    {
        "label": "Urdu to English translation",
        "label_ur": "اردو سے انگریزی ترجمہ",
        "category": "Translation",
        "language": "Urdu to English",
        "prompt": "اس جملے کا انگریزی میں ترجمہ کریں اور صرف ترجمہ لکھیں:\nصبح کی سیر صحت کے لیے اچھی ہے۔",
    },
    {
        "label": "English summarization",
        "category": "Summarization",
        "language": "English",
        "prompt": "Summarize in two sentences: A bakery tested reusable boxes for a month. Customers paid a refundable deposit, waste fell, but staff spent more time washing the boxes.",
    },
    {
        "label": "Urdu math word problem",
        "label_ur": "ریاضی کا سوال",
        "category": "Math",
        "language": "Urdu",
        "prompt": "ایک دکان پر تین کاپیاں ۲۴۰ روپے کی ہیں۔ پانچ کاپیاں کتنے روپے کی ہوں گی؟ سادہ حساب لکھیں۔",
    },
    {
        "label": "English to Urdu translation",
        "category": "Translation",
        "language": "English to Urdu",
        "prompt": "Translate into Urdu and output only the translation:\nPlease close the window before you leave.",
    },
]

def load_project_data():
    """Load shared project metadata, with a small fallback if the file is missing."""
    path = os.path.join(HERE, "project_data.json")
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {
            "project": {
                "title": "Building a Bilingual (Urdu-English) Compact Language Model",
                "subtitle": "Continual Pre-Training and Instruction Tuning of Qwen2.5-0.5B",
                "date": "December 2026",
            },
            "hero_stats": [],
            "pipeline": [],
            "dataset": {"rows": []},
            "cpt": {"settings": [], "mixes": []},
            "sft": {"runs": [], "settings": "", "data_note": ""},
            "evaluation": {"overall": [], "by_task_language": [], "findings": [], "q1": {}, "q2": {}},
            "failures": [],
            "limitations": [],
            "deployment": {"env_vars": [], "space_files": [], "model_files": []},
            "features": [],
        }


def load_examples():
    path = os.path.join(HERE, "sample_prompts.json")
    try:
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        out = []
        for row in rows:
            if isinstance(row, dict) and row.get("prompt"):
                out.append(
                    {
                        "label": row.get("label") or row["prompt"][:40],
                        "label_ur": row.get("label_ur"),
                        "category": row.get("category", ""),
                        "language": row.get("language", ""),
                        "prompt": row["prompt"],
                    }
                )
        if out:
            return out
    except Exception:
        pass
    return DEFAULT_EXAMPLES


def local_merged_exists():
    return os.path.isfile(os.path.join(LOCAL_MERGED_DIR, "config.json")) and os.path.isfile(
        os.path.join(LOCAL_MERGED_DIR, "model.safetensors")
    )


def resolve_target():
    """Pick a model from the deployment settings or the local merged folder."""
    model_id = os.getenv("MODEL_ID", "").strip()
    if not model_id:
        try:
            model_id = st.secrets.get("MODEL_ID", "").strip()
        except FileNotFoundError:
            pass
    if model_id:
        return {
            "mode": "merged",
            "source_kind": "local" if os.path.isdir(model_id) else "hub",
            "label": "Merged Urdu–English checkpoint",
            "model_id": model_id,
            "adapter_id": "",
            "fallback": False,
            "trained": True,
        }
    if local_merged_exists():
        return {
            "mode": "merged",
            "source_kind": "local",
            "label": "Local merged CPT+SFT model (model_registry/final_bilingual)",
            "model_id": LOCAL_MERGED_DIR,
            "adapter_id": "",
            "fallback": False,
            "trained": True,
        }
    if ADAPTER_ID:
        return {
            "mode": "adapter",
            "source_kind": "adapter",
            "label": "Urdu–English LoRA checkpoint",
            "model_id": BASE_MODEL,
            "adapter_id": ADAPTER_ID,
            "fallback": False,
            "trained": True,
        }
    return {
        "mode": "merged",
        "source_kind": "fallback",
        "label": "Instruction-tuned fallback",
        "model_id": FALLBACK_MODEL,
        "adapter_id": "",
        "fallback": True,
        "trained": False,
    }


def _from_pretrained(cls, source, dtype):
    """Support older (torch_dtype=) and newer (dtype=) transformers releases."""
    try:
        import transformers

        major = int(str(transformers.__version__).split(".")[0])
    except Exception:
        major = 4
    if major >= 5:
        try:
            return cls.from_pretrained(source, dtype=dtype, trust_remote_code=True)
        except TypeError:
            return cls.from_pretrained(source, torch_dtype=dtype, trust_remote_code=True)
    try:
        return cls.from_pretrained(source, torch_dtype=dtype, trust_remote_code=True)
    except TypeError:
        return cls.from_pretrained(source, dtype=dtype, trust_remote_code=True)


@st.cache_resource(show_spinner=False)
def load_bundle(model_id, adapter_id):
    """Load tokenizer and model once per process."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer_source = adapter_id or model_id
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)
        if getattr(tokenizer, "chat_template", None) is None:
            alt = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            if getattr(alt, "chat_template", None):
                tokenizer = alt
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)

    if adapter_id:
        from peft import PeftModel

        base = _from_pretrained(AutoModelForCausalLM, BASE_MODEL, dtype)
        model = PeftModel.from_pretrained(base, adapter_id)
        model = model.merge_and_unload()
    else:
        model = _from_pretrained(AutoModelForCausalLM, model_id, dtype)

    model.to(device)
    model.eval()
    try:
        model.config.use_cache = True
    except Exception:
        pass

    eos_ids = []
    for token in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(token)
        if tid is not None and tid != getattr(tokenizer, "unk_token_id", None) and tid not in eos_ids:
            eos_ids.append(int(tid))
    if tokenizer.eos_token_id is not None and int(tokenizer.eos_token_id) not in eos_ids:
        eos_ids.append(int(tokenizer.eos_token_id))
    if not eos_ids:
        eos_ids = [tokenizer.eos_token_id or 0]

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = eos_ids[0]

    return {
        "model": model,
        "tokenizer": tokenizer,
        "device": device,
        "eos_ids": eos_ids,
    }


def build_prompt(tokenizer, system_prompt, history):
    """Create a ChatML prompt from system prompt and conversation history."""
    messages = [{"role": "system", "content": system_prompt}] + history
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            pass
    chunks = []
    for msg in messages:
        chunks.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
    chunks.append("<|im_start|>assistant\n")
    return "".join(chunks)


def recent_history(messages, max_turns):
    """Keep the current user message plus up to max_turns previous pairs."""
    if not messages:
        return []
    hist = list(messages[-(2 * max_turns + 1):])
    while hist and hist[0]["role"] != "user":
        hist = hist[1:]
    return hist


def generate_reply(
    bundle,
    system_prompt,
    history,
    max_new_tokens,
    temperature,
    top_p,
    repetition_penalty=1.0,
):
    """Generate an assistant reply and return text plus status metadata."""
    import torch

    model = bundle["model"]
    tokenizer = bundle["tokenizer"]
    device = bundle["device"]

    prompt = build_prompt(tokenizer, system_prompt, history)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids)).to(device)

    kwargs = {
        "max_new_tokens": int(max_new_tokens),
        "pad_token_id": tokenizer.pad_token_id or bundle["eos_ids"][0],
        "eos_token_id": bundle["eos_ids"],
        "repetition_penalty": float(repetition_penalty),
    }
    if temperature is not None and temperature > 0.01:
        kwargs.update(
            do_sample=True,
            temperature=float(temperature),
            top_p=float(top_p),
        )
    else:
        kwargs.update(do_sample=False)

    started = time.time()
    with torch.inference_mode():
        output = model.generate(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
    elapsed = time.time() - started

    new_tokens = output[0][input_ids.shape[1]:]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    for marker in ("<|im_end|>", "<|endoftext|>"):
        reply = reply.replace(marker, "").strip()

    meta = {
        "elapsed": elapsed,
        "tokens": int(new_tokens.shape[0]),
        "hit_limit": int(new_tokens.shape[0]) >= int(max_new_tokens),
        "greedy": temperature is None or temperature <= 0.01,
    }
    return reply, meta


def load_with_fallback(target):
    """Load the requested model; fall back to FALLBACK_MODEL if it fails."""
    try:
        bundle = load_bundle(target["model_id"], target["adapter_id"])
        return bundle, target["label"], target["fallback"], None
    except Exception:
        if target["fallback"]:
            raise
        LOGGER.warning("The configured checkpoint could not load. Trying the fallback.", exc_info=True)
        bundle = load_bundle(FALLBACK_MODEL, "")
        return bundle, "Instruction-tuned fallback", True, "The configured checkpoint could not load."


def is_urdu_text(text):
    urdu = sum(1 for ch in text if "\u0600" <= ch <= "\u06FF")
    return urdu > 0


def esc(value):
    return html.escape(str(value))


def _pct(value):
    try:
        return float(str(value).replace("%", "").replace("+", "").strip())
    except Exception:
        return 0.0


def _num(value, default=0.0):
    try:
        return float(str(value).strip())
    except Exception:
        return default


def panel_title(title, summary=None):
    st.markdown(
        '<header class="page-heading"><h1>' + esc(title) + "</h1>"
        + ('<p>' + esc(summary) + '</p>' if summary else "")
        + "</header>",
        unsafe_allow_html=True,
    )


def render_table(headers, rows, numeric_from=1):
    parts = ['<div class="table-wrap"><table class="data"><thead><tr>']
    for index, value in enumerate(headers):
        cls = ' class="num"' if index >= numeric_from else ""
        parts.append(f"<th{cls} scope='col'>{esc(value)}</th>")
    parts.append("</tr></thead><tbody>")
    for row in rows:
        parts.append("<tr>")
        for index, value in enumerate(row):
            cls = ' class="num"' if index >= numeric_from else ""
            parts.append(f"<td{cls}>{esc(value)}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_stats(items):
    cards = []
    for item in items:
        note = item.get("note")
        cards.append(
            '<div class="stat-tile"><span>' + esc(item["label"]) + '</span>'
            '<strong>' + esc(item["value"]) + '</strong>'
            + ('<small>' + esc(note) + '</small>' if note else "")
            + '</div>'
        )
    if cards:
        st.markdown('<div class="stat-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)


def render_details(rows):
    entries = "".join(
        '<div><dt>' + esc(label) + '</dt><dd>' + esc(value) + '</dd></div>'
        for label, value in rows
    )
    st.markdown('<dl class="detail-list">' + entries + '</dl>', unsafe_allow_html=True)


def render_message(message):
    content = message["content"]
    is_urdu = is_urdu_text(content)
    icon = None if message["role"] == "user" else ":material/auto_awesome:"
    with st.chat_message(message["role"], avatar=icon):
        st.markdown(
            '<div class="msg-body" dir="' + ("rtl" if is_urdu else "auto") + '" lang="'
            + ("ur" if is_urdu else "en") + '">' + esc(content) + "</div>",
            unsafe_allow_html=True,
        )
        if message.get("meta"):
            st.markdown('<div class="message-meta">' + esc(message["meta"]) + "</div>", unsafe_allow_html=True)


def build_transcript(messages, model_label):
    lines = ["Zabaan — Urdu / English chat", f"Model: {model_label}", time.strftime("%Y-%m-%d %H:%M"), ""]
    for msg in messages:
        role = "You" if msg["role"] == "user" else "Zabaan"
        lines.extend((role, msg["content"]))
        if msg.get("meta"):
            lines.append("[" + msg["meta"] + "]")
        lines.append("")
    return "\n".join(lines)


SETTINGS_DEFAULTS = {
    "preset_name": "Balanced",
    **PRESETS["Balanced"],
    "max_new_tokens": 160,
    "history_turns": MAX_HISTORY_TURNS,
    "system_prompt": SYSTEM_PROMPT_DEFAULT,
}


def init_state():
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending_prompt", None)
    st.session_state.setdefault("runtime_status", {})
    st.session_state.starter_language = st.session_state.get("starter_language", "English")
    for key, default in SETTINGS_DEFAULTS.items():
        # Keep conversation settings when their widgets are absent on another page.
        st.session_state[key] = st.session_state.get(key, default)


def apply_preset():
    st.session_state.update(PRESETS[st.session_state.preset_name])


def reset_settings():
    st.session_state.update(SETTINGS_DEFAULTS)


def queue_prompt(prompt=None):
    if prompt is None:
        prompt = st.session_state.get("message_input")
    st.session_state.pending_prompt = (prompt or "").strip()


def clear_conversation():
    st.session_state.messages = []
    st.session_state.pending_prompt = None


def retry_reply():
    messages = st.session_state.messages
    if len(messages) >= 2 and messages[-2]["role"] == "user" and messages[-1]["role"] == "assistant":
        queue_prompt(messages[-2]["content"])
        del messages[-2:]


def model_status(target):
    runtime = st.session_state.runtime_status
    label = runtime.get("label", target["label"])
    if runtime.get("error") and not runtime.get("device"):
        return "Model unavailable", label, "warn"
    if runtime.get("fallback", target["fallback"]):
        return "Fallback model", label, "warn"
    source = target["source_kind"]
    if runtime.get("device"):
        return {
            "hub": "Trained model · Hub",
            "local": "Trained model · Local",
            "adapter": "Trained adapter",
        }[source], label, "ready"
    return {"hub": "Hub checkpoint", "local": "Local checkpoint", "adapter": "LoRA adapter"}[source], label, "waiting"


def sidebar(target):
    with st.sidebar:
        st.markdown(
            '<div class="wordmark"><span class="wordmark-icon" lang="ur" aria-hidden="true">ز</span>'
            '<div><strong>Zabaan</strong><small>Urdu / English workspace</small></div></div>',
            unsafe_allow_html=True,
        )
        with st.container(key="workspace-navigation"):
            page = st.radio(
                "Workspace navigation",
                ("Chat", "Model", "Evaluation", "Deployment"),
                key="workspace_page",
                label_visibility="collapsed",
                format_func={
                    "Chat": ":material/chat_bubble_outline: Chat",
                    "Model": ":material/account_tree: Model",
                    "Evaluation": ":material/bar_chart: Evaluation",
                    "Deployment": ":material/terminal: Deployment",
                }.get,
            )
        status, label, tone = model_status(target)
        st.markdown(
            '<div class="sidebar-status"><div class="connection ' + tone + '">'
            '<i aria-hidden="true"></i>' + esc(status) + '</div><div class="checkpoint">'
            + esc(label) + '</div></div>',
            unsafe_allow_html=True,
        )
    return page


def generation_controls():
    with st.expander("Model settings"):
        st.selectbox("Response style", list(PRESETS), key="preset_name", on_change=apply_preset)
        st.slider("Temperature", 0.0, 1.2, step=0.1, key="temperature", help="Zero uses deterministic decoding.")
        st.slider("Top-p", 0.1, 1.0, step=0.05, key="top_p")
        st.slider("Reply token limit", 32, 384, step=16, key="max_new_tokens")
        st.slider("Repetition penalty", 1.0, 1.5, step=0.05, key="repetition_penalty")
        history_limit = max(8, MAX_HISTORY_TURNS)
        st.slider("Prior turns", min(1, MAX_HISTORY_TURNS), history_limit, step=1, key="history_turns")
        st.text_area("System instruction", key="system_prompt", height=120)
        st.button("Reset settings", on_click=reset_settings, width="stretch")


def prompt_library(examples):
    with st.container(key="prompt-library"):
        if st.session_state.starter_language == "Urdu":
            st.markdown('<h3 class="urdu-prompts" dir="rtl" lang="ur">مثالی سوالات</h3>', unsafe_allow_html=True)
        else:
            st.markdown("### Prompt library")
        language = st.segmented_control(
            "Prompt language", ("English", "Urdu"), key="starter_language",
            label_visibility="collapsed",
        )
        selected_language = language or "English"
        for index, example in enumerate(examples):
            if example.get("language", "").startswith(selected_language):
                caption = (
                    example.get("label_ur") if selected_language == "Urdu" else None
                ) or example["label"].removeprefix("English QA: ")
                st.button(
                    caption[:1].upper() + caption[1:],
                    key=f"starter_{index}", on_click=queue_prompt,
                    args=(example["prompt"],), width="stretch",
                )


def show_welcome():
    if st.session_state.starter_language == "Urdu":
        direction = 'lang="ur" dir="rtl"'
        label = "اردو اور انگریزی"
        heading = "کسی بھی زبان میں<br>سوال کریں۔"
        summary = "سوال لکھیں، ترجمہ آزمائیں یا کسی عبارت کا خلاصہ بنائیں۔"
    else:
        direction = 'lang="en" dir="ltr"'
        label = "Urdu + English"
        heading = "Ask in either<br>language."
        summary = "Write a question, try a translation, or summarize a passage."
    st.markdown(
        f'<section class="chat-welcome" {direction}><div class="welcome-copy">'
        f'<div class="welcome-label">{label}</div><h1>{heading}</h1><p>{summary}</p></div>'
        '<div class="welcome-art" aria-hidden="true"><span lang="ur">زبان</span><i></i><b></b></div>'
        '</section>',
        unsafe_allow_html=True,
    )


def respond(target, prompt):
    st.session_state.messages.append({"role": "user", "content": prompt})
    render_message(st.session_state.messages[-1])
    state = st.session_state
    with st.spinner("Preparing a reply / جواب تیار ہو رہا ہے"):
        try:
            bundle, label, fallback, load_error = load_with_fallback(target)
            state.runtime_status = {
                "label": label, "device": bundle["device"], "fallback": fallback, "error": load_error,
            }
        except Exception:
            LOGGER.exception("The model could not load.")
            state.runtime_status = {"error": "The model could not load. See the app logs."}
            state.messages.append({
                "role": "assistant",
                "content": "The model could not load. Check MODEL_ID and the server logs, then retry.",
                "meta": "Model unavailable",
            })
            st.rerun()
        try:
            history = recent_history(state.messages, state.history_turns)
            reply, meta = generate_reply(
                bundle,
                (state.system_prompt or SYSTEM_PROMPT_DEFAULT).strip(),
                history,
                state.max_new_tokens,
                state.temperature,
                state.top_p,
                state.repetition_penalty,
            )
            reply = reply or "The model returned an empty reply. Adjust the generation settings and try again."
            meta_parts = [f"{meta['elapsed']:.1f}s", f"{meta['tokens']} tokens"]
            meta_parts.append("Deterministic" if meta["greedy"] else f"Temperature {state.temperature:.2f}")
            if meta["hit_limit"]:
                meta_parts.append("Token limit reached")
            meta_text = " · ".join(meta_parts)
        except Exception:
            LOGGER.exception("Model generation failed.")
            reply = "The model could not generate a reply. Check the app logs and retry."
            meta_text = "Generation failed"
    state.messages.append({"role": "assistant", "content": reply, "meta": meta_text})
    st.rerun()


def chat_view(target, examples):
    messages = st.session_state.messages
    pending = st.session_state.pending_prompt
    model_label = model_status(target)[1]
    with st.container(key="chat-layout"):
        conversation, tools = st.columns([2.25, 1], gap="large")
        with conversation:
            if not messages and not pending:
                show_welcome()
            else:
                panel_title("Conversation")
            with st.container(key="transcript"):
                for message in messages:
                    render_message(message)
                if pending:
                    st.session_state.pending_prompt = None
                    respond(target, pending)
            st.chat_input(
                "Message Zabaan / اپنا سوال لکھیں",
                key="message_input", on_submit=queue_prompt, max_chars=2000,
            )
            if messages:
                with st.container(key="conversation-actions"):
                    retry, download, clear = st.columns(3, gap="small")
                    with retry:
                        st.button("Retry reply", on_click=retry_reply, width="stretch")
                    with download:
                        st.download_button(
                            "Export chat", build_transcript(messages, model_label),
                            file_name="zabaan-chat.txt", mime="text/plain", width="stretch",
                        )
                    with clear:
                        with st.popover("Clear chat", width="stretch"):
                            st.write("Remove all messages from this conversation?")
                            st.button("Clear conversation", on_click=clear_conversation, width="stretch")
        with tools:
            prompt_library(examples)
            generation_controls()


def model_view(data):
    project = data.get("project", {})
    panel_title("How Zabaan was trained", project.get("subtitle"))
    render_stats(data.get("hero_stats", []))

    steps, recipe = st.columns([1, 1], gap="large")
    with steps:
        st.markdown("### Training timeline")
        timeline = ['<ol class="timeline">']
        for item in data.get("pipeline", []):
            timeline.append(
                "<li><strong>" + esc(item["title"]) + "</strong><p>" + esc(item["text"]) + "</p></li>"
            )
        st.markdown("".join(timeline) + "</ol>", unsafe_allow_html=True)
    with recipe:
        cpt = data.get("cpt", {})
        sft = data.get("sft", {})
        st.markdown("### Training recipe")
        with st.expander("Continual pre-training", expanded=True):
            render_details(
                [("Base model", cpt.get("model", BASE_MODEL)), ("Objective", "Next-token prediction")]
                + [(item["label"], item["value"]) for item in cpt.get("settings", [])]
            )
        with st.expander("Supervised fine-tuning"):
            runs = [
                (run["name"], f'{run["start"]} · Val loss {run["val_loss"]} · Accuracy {run["token_accuracy"]}')
                for run in sft.get("runs", [])
            ]
            render_details([("Settings", sft.get("settings", ""))] + runs)
            if sft.get("data_note"):
                st.caption(sft["data_note"])
        with st.expander("Dataset breakdown"):
            render_details([
                (row["component"], row["detail"]) for row in data.get("dataset", {}).get("rows", [])
            ])

def benchmark_chart(labels, series, axis_label, format_spec=".2f", domain=None):
    import altair as alt

    metric_order = [name for name, _ in series]
    records = [
        {"variant": label, "metric": name, "value": values[index]}
        for index, label in enumerate(labels)
        for name, values in series
    ]
    scale = alt.Scale(domain=domain) if domain is not None else alt.Scale()
    chart = (
        alt.Chart(alt.Data(values=records))
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("value:Q", title=axis_label, scale=scale, axis=alt.Axis(grid=True, format=format_spec, tickCount=6)),
            y=alt.Y("variant:N", sort=labels, title=None, axis=alt.Axis(labelLimit=130, ticks=False)),
            yOffset=alt.YOffset("metric:N", sort=metric_order),
            color=alt.Color(
                "metric:N", title=None,
                scale=alt.Scale(domain=metric_order, range=PALETTE[: len(metric_order)]),
                legend=alt.Legend(orient="top", columns=2, symbolType="square", symbolSize=100),
            ),
            tooltip=[
                alt.Tooltip("variant:N", title="Model"),
                alt.Tooltip("metric:N", title="Metric"),
                alt.Tooltip("value:Q", title=axis_label, format=format_spec),
            ],
        )
        .properties(height=max(160, len(labels) * (len(series) * 12 + 14)), background="transparent")
        .configure_axis(domain=False, labelColor="#4d655c", titleColor="#20382e", gridColor="#e0e7df")
        .configure_legend(labelColor="#20382e")
        .configure_view(stroke=None)
    )
    st.altair_chart(chart, theme=None, width="stretch")


def render_findings(question):
    if question.get("answer"):
        st.markdown(
            '<div class="finding"><strong>Finding</strong><p>' + esc(question["answer"]) + "</p></div>",
            unsafe_allow_html=True,
        )


def pretraining_results(data, question):
    st.markdown("### Language mix")
    if question.get("question"):
        st.write(question["question"])
    mixes = data.get("cpt", {}).get("mixes", [])
    if mixes:
        labels = [row["name"] for row in mixes]
        chart_type = st.segmented_control(
            "Perplexity chart", ("Absolute", "Change vs. base"), default="Absolute",
            key="perplexity_chart", label_visibility="collapsed",
        )
        with st.container(key="benchmark-plot"):
            if chart_type == "Change vs. base":
                benchmark_chart(labels, [
                    ("Urdu", [_pct(m["ur_change"]) / 100 for m in mixes]),
                    ("English", [_pct(m["en_change"]) / 100 for m in mixes]),
                ], "Change vs. base", ".1%")
            else:
                benchmark_chart(labels, [
                    ("Urdu", [_num(m["ur_ppl"]) for m in mixes]),
                    ("English", [_num(m["en_ppl"]) for m in mixes]),
                ], "Perplexity", ".1f")
        with st.expander("View training measurements"):
            render_table(
                ["Model", "Steps", "Val. loss", "Urdu PPL", "English PPL"],
                [
                    [m["name"], m["steps"], m["val_loss"],
                     f'{m["ur_ppl"]} ({m["ur_change"]})', f'{m["en_ppl"]} ({m["en_change"]})']
                    for m in mixes
                ],
            )
    render_findings(question)


def instruction_results(evaluation):
    question = evaluation.get("q2", {})
    st.markdown("### Instruction following")
    if question.get("question"):
        st.write(question["question"])
    render_stats(question.get("stats", []))

    overall = evaluation.get("overall", [])
    dimensions = [
        ("Correctness", "correctness"), ("Instruction following", "instruction_following"),
        ("Language consistency", "language_consistency"), ("Fluency", "fluency"),
    ]
    if overall:
        with st.container(key="benchmark-plot"):
            benchmark_chart(
                [model["model"] for model in overall],
                [(label, [_num(model[key]) for model in overall]) for label, key in dimensions],
                "Judge score (1–5)", domain=[0, 5],
            )
        with st.expander("View scores by model"):
            render_table(
                ["Model"] + [label for label, _ in dimensions] + ["Overall"],
                [
                    [model["model"]] + [model[key] for _, key in dimensions] + [model["overall"]]
                    for model in overall
                ],
            )
    by_task = evaluation.get("by_task_language", [])
    if by_task:
        with st.expander("View scores by task and language"):
            keys = ("model", "qa_en", "qa_ur", "sum_en", "sum_ur", "tr_en", "tr_ur", "overall")
            render_table(
                ["Model", "QA EN", "QA UR", "Summary EN", "Summary UR", "Translation EN", "Translation UR", "Overall"],
                [[row[key] for key in keys] for row in by_task],
            )
    render_findings(question)


def evaluation_view(data):
    evaluation = data.get("evaluation", {})
    panel_title("Model evaluation", "Compare held-out perplexity and bilingual instruction-following scores.")
    category = st.segmented_control(
        "Evaluation section", ("Pre-training", "Instruction tuning", "Limitations"),
        default="Pre-training", label_visibility="collapsed",
    )
    if category == "Instruction tuning":
        instruction_results(evaluation)
    elif category == "Limitations":
        st.markdown("### Failure cases")
        for item in data.get("failures", []):
            with st.expander(item["title"]):
                st.write(item["text"])
        with st.expander("Study limitations", expanded=True):
            for item in data.get("limitations", []):
                st.markdown("- " + item)
        if evaluation.get("findings"):
            with st.expander("Additional observations"):
                for item in evaluation["findings"]:
                    st.markdown("- " + item)
    else:
        pretraining_results(data, evaluation.get("q1", {}))
    if evaluation.get("protocol"):
        with st.expander("Evaluation protocol"):
            st.write(evaluation["protocol"])


def deployment_view(data, target):
    panel_title("Deployment", "Inspect the model source and configure your own hosted instance.")
    details = data.get("deployment", {})
    runtime = st.session_state.runtime_status
    status, label, _ = model_status(target)
    device = runtime.get("device")
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("### Active model")
        render_details([
            ("Status", status),
            ("Checkpoint", label),
            ("Device", device.upper() if device else "Loads on first prompt"),
            ("Local checkpoint", details.get("model_path", "model_registry/final_bilingual")),
            ("Merged weight size", details.get("model_size", "1.98 GB (float32)")),
        ])
        if runtime.get("error"):
            st.warning(runtime["error"])
        with st.expander("Environment variables"):
            render_details([(item["name"], item["meaning"]) for item in details.get("env_vars", [])])
    with right:
        st.markdown("### Streamlit Community Cloud")
        render_details([("Main file", "streamlit_app/app.py"), ("Python", "3.11")])
        st.code('MODEL_ID = "owner/model-name"', language="toml")
        st.caption("Add this in Streamlit Secrets. For a private model, also add a read token as HF_TOKEN.")
        with st.expander("Run locally"):
            st.code(
                "python -m pip install -r streamlit_app/requirements.txt\n"
                "python -m streamlit run streamlit_app/app.py",
                language="powershell",
            )
        with st.expander("Deployment files"):
            model_files = " · ".join(details.get("model_files", []))
            app_files = " · ".join(details.get("space_files", []))
            render_details([("Model repository", model_files), ("Docker Space", app_files)])


def main():
    st.set_page_config(page_title="Zabaan | Urdu + English", page_icon="ز", layout="wide", initial_sidebar_state="auto")
    styles_path = os.path.join(HERE, "styles.css")
    with open(styles_path, encoding="utf-8") as stylesheet:
        st.markdown(f"<style>{stylesheet.read()}</style>", unsafe_allow_html=True)
    init_state()
    target = resolve_target()
    page = sidebar(target)
    if page == "Chat":
        chat_view(target, load_examples())
    elif page == "Model":
        model_view(load_project_data())
    elif page == "Evaluation":
        evaluation_view(load_project_data())
    else:
        deployment_view(load_project_data(), target)


if __name__ == "__main__":
    main()
