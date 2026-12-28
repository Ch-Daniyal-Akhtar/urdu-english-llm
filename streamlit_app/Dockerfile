FROM python:3.11-slim

RUN useradd --create-home --uid 1000 app
ENV PATH="/home/app/.local/bin:${PATH}"
USER app
WORKDIR /home/app/app

COPY --chown=app:app requirements.txt ./
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2" \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY --chown=app:app app.py styles.css project_data.json sample_prompts.json ./
COPY --chown=app:app .streamlit/ .streamlit/

EXPOSE 7860
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=7860", "--server.headless=true"]
