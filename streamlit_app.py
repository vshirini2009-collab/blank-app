import os
import requests
import streamlit as st
from groq import Groq

APP_TITLE = "Rancidity Predictor AI"
OFF_HEADERS = {"User-Agent": "RancidityPredictor/1.0 (student project)"}
GROQ_MODEL = "openai/gpt-oss-120b"

st.set_page_config(page_title=APP_TITLE, page_icon="🥜", layout="wide")

st.markdown("""
<style>
.main {max-width: 1100px; padding-top: 1.5rem;}
.hero {padding: 1.5rem; border-radius: 18px; background: linear-gradient(120deg,#0b3b36,#126b63); color:white;}
.small-note {color:#667085;font-size:.9rem}
div[data-testid="stMetric"] {background:#f5f8f7;padding:14px;border-radius:12px}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>🥜 Rancidity Predictor AI</h1><p>Explore food composition and storage conditions with an experimental oxidation-risk screening assistant.</p></div>', unsafe_allow_html=True)
st.write("Enter a product barcode or search by product name, then provide the storage conditions.")

@st.cache_data(ttl=3600, show_spinner=False)
def get_off_product(barcode: str):
    url = f"https://world.openfoodfacts.org/api/v2/product/{barcode}.json"
    r = requests.get(url, headers=OFF_HEADERS, timeout=20)
    r.raise_for_status()
    payload = r.json()
    if payload.get("status") != 1:
        return None
    return payload.get("product", {})

@st.cache_data(ttl=1800, show_spinner=False)
def search_off_products(query: str):
    url = "https://world.openfoodfacts.org/cgi/search.pl"
    params = {"search_terms": query, "search_simple": 1, "action": "process",
              "json": 1, "page_size": 8}
    r = requests.get(url, params=params, headers=OFF_HEADERS, timeout=25)
    r.raise_for_status()
    return r.json().get("products", [])

@st.cache_data(ttl=86400, show_spinner=False)
def pubchem_molecular_weights():
    acids = ["Oleic acid", "Linoleic acid", "Palmitic acid"]
    out = {}
    for acid in acids:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{acid}/property/MolecularWeight/JSON"
        try:
            r = requests.get(url, timeout=15)
            r.raise_for_status()
            out[acid] = r.json()["PropertyTable"]["Properties"][0]["MolecularWeight"]
        except Exception:
            out[acid] = None
    return out

def get_nutrition(product):
    n = product.get("nutriments") or {}
    keys = {
        "Energy (kcal)": "energy-kcal_100g",
        "Total fat (g)": "fat_100g",
        "Saturated fat (g)": "saturated-fat_100g",
        "Monounsaturated fat (g)": "monounsaturated-fat_100g",
        "Polyunsaturated fat (g)": "polyunsaturated-fat_100g",
        "Protein (g)": "proteins_100g",
    }
    return {label: n.get(key) for label, key in keys.items()}

def calculate_experimental_score(nutrition, temperature, humidity, oxygen, light):
    # Retains the prototype's illustrative weighted score. It is NOT validated.
    pu = nutrition.get("Polyunsaturated fat (g)")
    mu = nutrition.get("Monounsaturated fat (g)")
    if pu is None or mu is None:
        return None, ["The product record does not contain both MUFA and PUFA values. No substitute values were invented."]
    score = float(pu) * 0.5 + float(mu) * 0.2
    if temperature > 30: score += 20
    if humidity > 70: score += 10
    if oxygen > 15: score += 20
    if light: score += 10
    return round(min(score, 100), 2), []

def make_agent_answer(question, product, nutrition, conditions, score, warnings, pubchem):
    key = os.getenv("GROQ_API_KEY", "").strip()
    try:
        key = st.secrets.get("GROQ_API_KEY", key).strip()
    except Exception:
        pass
    if not key:
        return None, "Add GROQ_API_KEY in the app's Streamlit secrets to enable the AI explanation. The product and condition analysis below still works."
    client = Groq(api_key=key)
    context = {
        "product": {
            "name": product.get("product_name"),
            "brand": product.get("brands"),
            "barcode": product.get("code"),
            "nutrition_per_100g": nutrition
        },
        "storage_conditions": conditions,
        "experimental_score": score,
        "warnings": warnings,
        "PubChem_molecular_weights_g_per_mol": pubchem
    }
    system = """You are the explanation assistant for a student Rancidity Predictor prototype.
Use only the supplied context. Never invent missing fatty-acid values or claim the score is scientifically validated.
Explain that the score is an experimental heuristic, not a measured rancidity result, probability, food-safety verdict, or validated remaining shelf life.
Distinguish food composition from storage conditions. Give cautious practical storage suggestions.
If data are missing, say so clearly. Do not claim food is safe to eat."""
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": "User question: " + question + "\n\nProject data:\n" + str(context)}
        ],
        temperature=0.2,
        max_tokens=700
    )
    return response.choices[0].message.content, None

with st.sidebar:
    st.header("Storage conditions")
    temperature = st.slider("Temperature (°C)", -5, 60, 35)
    humidity = st.slider("Relative humidity (%)", 0, 100, 80)
    oxygen = st.slider("Oxygen (%)", 0, 21, 21)
    light = st.toggle("Exposed to light", value=True)
    storage_days = st.number_input("Storage duration (days)", min_value=0, max_value=730, value=10)
    st.caption("These are user-entered conditions, not live sensor readings.")

tab_barcode, tab_search = st.tabs(["Find by barcode", "Search product"])
with tab_barcode:
    barcode = st.text_input("Product barcode", value="20014384", help="Example barcode from your earlier notebook.")
    load_barcode = st.button("Load product", type="primary")
with tab_search:
    query = st.text_input("Product name", value="roasted peanuts")
    search_button = st.button("Search products")

if "product" not in st.session_state:
    st.session_state.product = None
if "search_results" not in st.session_state:
    st.session_state.search_results = []

if load_barcode:
    try:
        with st.spinner("Loading product information..."):
            st.session_state.product = get_off_product(barcode.strip())
        if not st.session_state.product:
            st.error("Product not found in Open Food Facts. Try searching by name.")
    except Exception as e:
        st.error(f"Could not retrieve product: {e}")

if search_button:
    try:
        with st.spinner("Searching Open Food Facts..."):
            results = search_off_products(query.strip())
        st.session_state.search_results = [p for p in results if p.get("code")]
        if not st.session_state.search_results:
            st.warning("No matching products were found.")
    except Exception as e:
        st.error(f"Product search failed: {e}")

if st.session_state.search_results:
    choices = st.session_state.search_results
    labels = [f"{p.get('product_name') or 'Unnamed product'} — {p.get('brands') or 'Brand not listed'} — {p.get('code')}" for p in choices]
    selected = st.selectbox("Choose a matching product", range(len(choices)), format_func=lambda i: labels[i], key="product_choice")
    if st.button("Use selected product"):
        try:
            st.session_state.product = get_off_product(choices[selected]["code"])
            st.session_state.search_results = []
            st.rerun()
        except Exception as e:
            st.error(f"Could not load selected product: {e}")

product = st.session_state.product
if product:
    nutrition = get_nutrition(product)
    conditions = {"temperature_C": temperature, "relative_humidity_percent": humidity,
                  "oxygen_percent": oxygen, "light_exposure": light, "storage_days": storage_days}
    st.subheader("Product profile")
    st.write(f"**{product.get('product_name') or 'Unnamed product'}**  ·  {product.get('brands') or 'Brand not listed'}")
    st.caption(f"Barcode: {product.get('code') or 'Not available'} · Data source: Open Food Facts")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total fat", f"{nutrition['Total fat (g)']} g" if nutrition["Total fat (g)"] is not None else "Not listed", "per 100 g")
    c2.metric("Saturated fat", f"{nutrition['Saturated fat (g)']} g" if nutrition["Saturated fat (g)"] is not None else "Not listed", "per 100 g")
    c3.metric("PUFA", f"{nutrition['Polyunsaturated fat (g)']} g" if nutrition["Polyunsaturated fat (g)"] is not None else "Missing", "per 100 g")
    st.subheader("Nutrition details (per 100 g)")
    st.dataframe([{"Nutrient": k, "Value": v if v is not None else "Not available"} for k,v in nutrition.items()], use_container_width=True, hide_index=True)

    score, warnings = calculate_experimental_score(nutrition, temperature, humidity, oxygen, light)
    st.subheader("Experimental oxidation screening")
    if score is None:
        st.warning("A score cannot be calculated because the product record is missing required fatty-acid values.")
    else:
        st.metric("Prototype score", f"{score}/100")
        st.progress(score / 100)
    for warning in warnings:
        st.info(warning)

    st.subheader("Storage conditions used")
    st.json(conditions)

    with st.expander("PubChem fatty-acid reference information"):
        try:
            st.json(pubchem_molecular_weights())
            st.caption("PubChem values shown are molecular weights of named compounds; they do not provide the amount of each fatty acid in this product.")
        except Exception:
            st.info("PubChem information is temporarily unavailable.")

    question = st.text_area("Ask the AI agent", value="Analyze this product and explain what the available data can and cannot tell me. Give practical storage recommendations.")
    if st.button("Ask Rancidity Predictor AI", type="primary"):
        try:
            with st.spinner("Preparing AI explanation..."):
                answer, error = make_agent_answer(question, product, nutrition, conditions, score, warnings, pubchem_molecular_weights())
            if error:
                st.warning(error)
            if answer:
                st.markdown("### AI analysis")
                st.write(answer)
        except Exception as e:
            st.error(f"AI request failed: {e}")

st.divider()
st.markdown("**Important scientific limitation:** This is an educational prototype. The weighted score is an unvalidated heuristic. It does not measure oxidation, establish food safety, predict a validated shelf life, or replace laboratory testing. Open Food Facts values may be missing or user-submitted.")
