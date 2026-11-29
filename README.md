# Rancidity Predictor AI — Streamlit website

This deployment package turns the existing Colab prototype into a Streamlit web app.

## Included integrations
- Open Food Facts: product barcode lookup and product-name search
- PubChem: molecular-weight reference for oleic, linoleic and palmitic acids
- Groq: AI explanation using the project context (optional secret)
- User-entered storage conditions

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository.
2. Upload `streamlit_app.py` and `requirements.txt` to the repository root.
3. In Streamlit Community Cloud, choose **New app**, select that repository, and set the main file to `streamlit_app.py`.
4. In the app settings → **Secrets**, add:
   `GROQ_API_KEY = "your_groq_key"`
5. Deploy.

Never put API keys in the Python file or commit them to GitHub.

## Important
The notebook's original weighted risk formula is an experimental heuristic, not a validated scientific model. This website deliberately refuses to calculate a score when the product's MUFA or PUFA values are missing instead of silently substituting estimated values. The score is not a probability, safety verdict, measured oxidation result, or validated shelf-life estimate.
