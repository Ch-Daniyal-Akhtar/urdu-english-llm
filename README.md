# Urdu–English Compact Language Model

A Streamlit chat app and research repository for Qwen2.5-0.5B adapted to Urdu and English through continual pre-training (CPT) and supervised fine-tuning (SFT).

## Project team

| Name | Student ID | Role |
| --- | --- | --- |
| Ch Daniyal | 453835 | Repository lead |
| Syed Danish | 463657 | Team member |
| Malik Hassaan | 460233 | Team member |

The checkpoint and benchmark results come from the original research project. Its authors are credited in the [model card](model_registry/final_bilingual/README.md) and [technical report](submission/Final_Project_Report.docx).

## Run locally

Use Python 3.11 and run these commands from the repository root.

```powershell
python -m pip install -r streamlit_app/requirements.txt
python -m streamlit run streamlit_app/app.py
```

To use the trained checkpoint, place its complete files in `model_registry/final_bilingual/`, or set `MODEL_ID` before starting Streamlit.

```powershell
$env:MODEL_ID = "YOUR_HF_USERNAME/qwen2.5-0.5b-urdu-english-cpt-sft"
python -m streamlit run streamlit_app/app.py
```

The app uses `Qwen/Qwen2.5-0.5B-Instruct` as its labeled fallback. Git tracks the checkpoint configuration and model card. Obtain `model.safetensors` and `tokenizer.json` separately to run or publish the trained checkpoint.

## Deploy under your account

Create a Docker Space on Hugging Face under your own account. Upload the contents of `streamlit_app/` to the Space root and set the `MODEL_ID` variable to a model repository the Space can read. For a private model, add an `HF_TOKEN` secret with read access.

The [deployment guide](streamlit_app/DEPLOYMENT_INSTRUCTIONS.txt) includes commands for uploading the model and the app.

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
