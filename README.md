# Zabaan

A bilingual Streamlit workspace for chatting in Urdu and English with a fine-tuned Qwen2.5-0.5B checkpoint. The app includes a bilingual prompt library, right-to-left Urdu rendering, and interactive model evaluation.

## Project team

| Name | Student ID | Role |
| --- | --- | --- |
| Ch Daniyal | 453835 | Repository lead |
| Syed Danish | 463657 | Team member |
| Malik Hassaan | 460233 | Team member |

The checkpoint and benchmark results come from the original research project. Its authors are credited in the [technical report](submission/Final_Project_Report.docx).

## Run locally

Use Python 3.11 and run these commands from the repository root.

```powershell
python -m pip install -r streamlit_app/requirements.txt
python -m streamlit run streamlit_app/app.py
```

To use the trained checkpoint, place its complete files in `model_registry/final_bilingual/`, or set `MODEL_ID` before starting Streamlit.

```powershell
$env:MODEL_ID = "owner/model-name"
python -m streamlit run streamlit_app/app.py
```

The app loads the model on the first prompt. Git tracks the checkpoint configuration and model card. When using the hosted checkpoint, Streamlit downloads the weights and tokenizer directly from Hugging Face. If a trained model is unavailable, the app labels the Qwen2.5-0.5B-Instruct fallback.

## Deploy on Streamlit Community Cloud

Open the prefilled deployment form and grant Streamlit access to the project repository if prompted. [GitHub repository](https://github.com/Ch-Daniyal-Akhtar/urdu-english-llm) · [Deploy Zabaan](https://share.streamlit.io/deploy?repository=Ch-Daniyal-Akhtar%2Furdu-english-llm&branch=main&mainModule=streamlit_app%2Fapp.py)

| Setting | Value |
| --- | --- |
| GitHub repository | `Ch-Daniyal-Akhtar/urdu-english-llm` |
| Branch | `main` |
| Main file path | `streamlit_app/app.py` |
| Python version | `3.11` |

Add the hosted checkpoint's repository ID in **Advanced settings → Secrets**.

```toml
MODEL_ID = "owner/model-name"
```

After deploying, send a prompt and check for **Trained model · Hub**. The public checkpoint can be read anonymously. For a private checkpoint, add a Hugging Face read token as `HF_TOKEN`. See the [deployment guide](streamlit_app/DEPLOYMENT_INSTRUCTIONS.txt) for local and Docker Space instructions.

## Repository structure

| Folder | Contents |
| --- | --- |
| [`streamlit_app/`](streamlit_app/) | Bilingual chat interface, sample prompts, and Docker Space files |
| [`notebooks/`](notebooks/) | Kaggle notebooks for fine-tuning and evaluation |
| [`model_registry/final_bilingual/`](model_registry/final_bilingual/) | Merged checkpoint configuration and model card |
| [`artifacts/`](artifacts/) | Training logs, loss curves, and benchmark outputs |
| [`src/eval/`](src/eval/) | Perplexity and LLM judge evaluation code |
| [`docs/`](docs/) | Assignment brief and original project notes |
| [`submission/`](submission/) | Technical report and figures |

## Training and evaluation

The project curated 187,948 Urdu training documents and 85,000 English replay documents from FineWeb-Edu. It compared four Urdu/English CPT mixes using LoRA, then fine-tuned both the selected CPT checkpoint and the base model on bilingual ChatML data. Evaluation covered held-out perplexity and 60 bilingual prompts scored by an LLM judge.

| Model | Urdu perplexity | English perplexity | Judge score (1–5) |
| --- | ---: | ---: | ---: |
| Base Qwen2.5-0.5B | 12.48 | 14.94 | 2.17 |
| Qwen2.5-0.5B-Instruct | — | — | 2.56 |
| Direct-SFT | — | — | 2.27 |
| CPT+SFT | 7.46 | 16.56 | 2.31 |

More Urdu data lowered Urdu perplexity during CPT. At equal 200-step budgets, the 75/25 mix gave the best balance across the two languages. In the bilingual prompt benchmark, the difference between CPT+SFT and Direct-SFT was small and its 95% interval included zero. Translation was weak, and both SFT models reached the 192-token limit on every benchmark response.

See the [benchmark analysis](artifacts/benchmark/member4_analysis.md) for the detailed results. The original [data folder](https://drive.google.com/drive/folders/1dDO3AtKpVju8ArfU-ZEqtax4TbOeX8YR?usp=sharing) and [CPT adapters and metrics](https://drive.google.com/file/d/1Hky4EOPnfN6mUpkCSBKsOpOcDN7JSEfM/view?usp=drive_link) are hosted separately.

## License

[Apache-2.0](LICENSE)
