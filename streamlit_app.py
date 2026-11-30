import os
import base64
from io import BytesIO

import requests
import streamlit as st
from groq import Groq
from PIL import Image

APP_TITLE = "Rancidity Predictor AI"
OFF_HEADERS = {"User-Agent": "RancidityPredictor/2.0 (student project)"}
GROQ_VISION_MODEL = "qwen/qwen3.8-27b"

st.set_page_config(page_title=APP_TITLE, page_icon="🥜", layout="centered")

st.markdown("""
<style>
.block-container {max-width: 900px; padding-top: 1.1rem; padding-bottom: 3rem;}
.hero {padding: 1.5rem; border-radius: 20px; background: linear-gradient(125deg,#0b3b36,#167d68); color: white; margin-bottom: 1rem;}
.hero h1 {color: white; font-size: 2rem; margin-bottom: .35rem;}
.hero p {color: #e5fff6; font-size: 1rem; margin: 0;}
div.stButton > button {min-height: 3rem; width: 100%; border-radius: 12px; font-weight: 650;}
div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.25); border-radius: 14px; padding: 12px;}
div[data-testid="stFileUploader"] {border: 1px dashed rgba(40,150,110,.7); border-radius: 14px; padding: .5rem;}
@media(max-width:600px) {.block-container{padding-left:1rem;padding-right:1rem}.hero h1{font-size:1.55rem}}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>🥜 Rancidity Predictor AI</h1>
<p>Upload photos of your food and its storage place to receive an AI-assisted screening report.</p>
</div>
""", unsafe_allow_html=True)

st.info("Take two pictures: one of the food and one of where it is stored. Add actual storage readings if you have them.")

@st.cache_data(ttl=3600, show_spinner=False)
def get_off_product(barcode: str):
    url = f"https://world.openfoodfacts.org/api/v2/product/{barcode}.json"
    r = requests.get(url, headers=OFF_HEADERS, timeout=20)
    r.raise_for_status()
    data = r.json()
    return data.get("product", {}) if data.get("status") == 1 else None

@st.cache_data(ttl=1800, show_spinner=False)
def search_off_products(query: str):
    url = "https://world.openfoodfacts.org/cgi/search.pl"
    params = {"search_terms": query, "search_simple": 1, "action": "process", "json": 1, "page_size": 8}
    r = requests.get(url, params=params, headers=OFF_HEADERS, timeout=25)
    r.raise_for_status()
    return r.json().get("products", [])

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

def experimental_score(nutrition, temperature, humidity, oxygen, light):
    pufa = nutrition.get("Polyunsaturated fat (g)")
    mufa = nutrition.get("Monounsaturated fat (g)")
    if pufa is None or mufa is None:
        return None, "A score cannot be calculated because the food database is missing MUFA or PUFA values. Missing values are not guessed."
    score = float(pufa) * 0.5 + float(mufa) * 0.2
    if temperature > 30:
        score += 20
    if humidity > 70:
        score += 10
    if oxygen > 15:
        score += 20
    if light:
        score += 10
    return round(min(score, 100), 2), None

def image_to_data_url(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")
    image.thumbnail((1200, 1200))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return "data:image/jpeg;base64," + encoded, image

def get_groq_key():
    key = os.getenv("GROQ_API_KEY", "").strip()
    try:
        key = st.secrets.get("GROQ_API_KEY", key).strip()
    except Exception:
        pass
    return key

def analyze_photos(food_data_url, storage_data_url, extra_context):
    key = get_groq_key()
    if not key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it in Streamlit app Settings → Secrets.")
    client = Groq(api_key=key)
    prompt = f"""
You are a concise food-storage analyst. Examine both images and the supplied context.
FOOD PHOTO: identify the food and visible condition.
STORAGE PHOTO: identify only visible storage features.
User-provided information: {extra_context}

Return ONLY these four short sections, in this order, under 90 words total:

### ⏳ Remaining Shelf Life
If a credible food-specific shelf-life baseline, packaging/opening status,
and actual storage history are available, provide a cautious preliminary
remaining range in days and state that it is unvalidated.
Otherwise write exactly: Insufficient data for a reliable day estimate.
Do NOT invent a number or derive days from appearance or an oxidation score.

### Oxidation / Freshness Risk
Low / Moderate / High / Cannot determine (preliminary only).

### Main Reason
One brief sentence distinguishing visible observations from inference.

### Recommended Action
Two short practical storage suggestions.

Never infer exact temperature, humidity, oxygen, microbial safety or chemical
rancidity from photographs. Do not declare the food safe or unsafe.
"""
    result = client.chat.completions.create(
        model=GROQ_VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "text", "text": "FOOD PHOTO:"},
                {"type": "image_url", "image_url": {"url": food_data_url}},
                {"type": "text", "text": "STORAGE LOCATION PHOTO:"},
                {"type": "image_url", "image_url": {"url": storage_data_url}},
            ],
        }],
        temperature=0.2,
        max_tokens=300,
    )
    return result.choices[0].message.content

# 1. Upload two images
st.markdown("### 1️⃣ Upload your pictures")
food_file = st.file_uploader("📷 Picture 1 — Food", type=["jpg", "jpeg", "png"], help="Take a clear picture of the food or its package.")
storage_file = st.file_uploader("🏠 Picture 2 — Storage place", type=["jpg", "jpeg", "png"], help="Take a picture of the warehouse, room, refrigerator, or shop where it is kept.")

if food_file:
    st.image(food_file, caption="Food photo", use_container_width=True)
if storage_file:
    st.image(storage_file, caption="Storage-place photo", use_container_width=True)

# 2. Optional context and actual readings
st.markdown("### 2️⃣ Add details (optional)")
location_type = st.selectbox("Where is the food stored?", ["Warehouse", "Room / pantry", "Refrigerator", "Retail shop", "Vehicle / transport", "Other / not sure"])
product_name = st.text_input("Food name (if you know it)", placeholder="Example: roasted peanuts")
with st.expander("Add measured storage readings (optional)"):
    st.caption("Enter readings from a thermometer or sensor if available. Do not estimate values from the photo.")
    has_temperature = st.checkbox("I measured temperature", value=False)
    temperature = st.number_input("Temperature (°C)", min_value=-30.0, max_value=80.0, value=25.0, step=0.5)
    has_humidity = st.checkbox("I measured humidity", value=False)
    humidity = st.number_input("Relative humidity (%)", min_value=0.0, max_value=100.0, value=50.0, step=1.0)
    has_oxygen = st.checkbox("I measured oxygen", value=False)
    oxygen = st.number_input("Oxygen (%)", min_value=0.0, max_value=100.0, value=21.0, step=0.5)
    days_stored = st.number_input("Days in storage (if known)", min_value=0, max_value=5000, value=0, step=1)
    light_exposure = st.selectbox("Direct light exposure", ["Not sure", "Yes", "No"])

# 3. Optional Open Food Facts lookup
with st.expander("Optional: add product nutrition data"):
    lookup_mode = st.radio("Find product using", ["Product name", "Barcode"], horizontal=True)
    if lookup_mode == "Product name":
        lookup_text = st.text_input("Search food product", placeholder="Example: roasted peanuts", key="off_query")
        if st.button("Search Open Food Facts"):
            try:
                st.session_state.off_results = [p for p in search_off_products(lookup_text.strip()) if p.get("code")]
                if not st.session_state.off_results:
                    st.warning("No matching products found.")
            except Exception as e:
                st.error(f"Product search failed: {e}")
    else:
        lookup_text = st.text_input("Product barcode", key="off_barcode")
        if st.button("Find barcode"):
            try:
                st.session_state.off_product = get_off_product(lookup_text.strip())
                if not st.session_state.off_product:
                    st.warning("Product not found.")
            except Exception as e:
                st.error(f"Product lookup failed: {e}")

if "off_results" not in st.session_state:
    st.session_state.off_results = []
if "off_product" not in st.session_state:
    st.session_state.off_product = None

if st.session_state.off_results:
    choices = st.session_state.off_results
    labels = [f"{p.get('product_name') or 'Unnamed'} — {p.get('brands') or 'Brand not listed'}" for p in choices]
    selected = st.selectbox("Choose product", range(len(choices)), format_func=lambda i: labels[i])
    if st.button("Use selected product"):
        try:
            st.session_state.off_product = get_off_product(choices[selected]["code"])
            st.session_state.off_results = []
        except Exception as e:
            st.error(f"Could not load selected product: {e}")

if st.session_state.off_product:
    p = st.session_state.off_product
    st.caption(f"Nutrition source: Open Food Facts · {p.get('product_name') or 'Product name not listed'}")
    nutrition = get_nutrition(p)
    with st.expander("View nutrition details"):
        st.dataframe([{"Nutrient (per 100 g)": k, "Value": v if v is not None else "Not available"} for k, v in nutrition.items()], use_container_width=True, hide_index=True)

# 4. Generate report
st.markdown("### 3️⃣ Generate your report")
st.caption("The AI will inspect visible details in both photos. Optional readings and product data are included when provided.")
if st.button("🔍 Analyse my food and storage", type="primary", disabled=not (food_file and storage_file)):
    try:
        with st.spinner("Analysing both pictures..."):
            food_url, _ = image_to_data_url(food_file)
            storage_url, _ = image_to_data_url(storage_file)
            context = {
                "user_food_name": product_name or None,
                "selected_storage_type": location_type,
                "measured_temperature_C": temperature if has_temperature else None,
                "measured_relative_humidity_percent": humidity if has_humidity else None,
                "measured_oxygen_percent": oxygen if has_oxygen else None,
                "days_stored": days_stored,
                "direct_light_exposure": light_exposure,
                "Open_Food_Facts_product": (st.session_state.off_product or {}).get("product_name"),
                "nutrition_per_100g": get_nutrition(st.session_state.off_product) if st.session_state.off_product else None,
            }
            report = analyze_photos(food_url, storage_url, context)
            st.session_state.photo_report = report
    except Exception as e:
        st.error(f"Could not complete the photo analysis: {e}")

if "photo_report" in st.session_state and st.session_state.photo_report:
    st.markdown("### ⏳ Remaining shelf life assessment")
    st.markdown(st.session_state.photo_report)

    if st.session_state.off_product:
        n = get_nutrition(st.session_state.off_product)
        if has_temperature and has_humidity and has_oxygen:
            score, reason = experimental_score(
                n, temperature, humidity, oxygen, light_exposure == "Yes"
            )
        else:
            score, reason = None, "Enter actual temperature, humidity, and oxygen measurements to calculate the experimental score."
        with st.expander("Experimental oxidation screening (optional)"):
            if score is None:
                st.warning(reason)
            else:
                st.metric("Experimental screening score", f"{score} / 100")
                st.progress(score / 100)
            st.caption("Unvalidated heuristic; not a shelf-life or safety measurement.")
        # End optional oxidation screening


st.divider()
with st.expander("ℹ️ Important information"):
    st.write(
        "Photo analysis describes visible features only. A picture cannot confirm chemical rancidity, "
        "microbial contamination, food safety, or remaining shelf life. Temperature, humidity and oxygen "
        "must come from actual measurements, not guesses from an image. This is an educational prototype."
    )

