import os
import requests
import streamlit as st
from groq import Groq

APP_TITLE = "Rancidity Predictor AI"
OFF_HEADERS = {"User-Agent": "RancidityPredictor/1.0 (student project)"}
GROQ_MODEL = "openai/gpt-oss-120b"

st.set_page_config(page_title=APP_TITLE, page_icon="🥜", layout="centered")
st.markdown("""
<style>
.block-container{max-width:850px;padding-top:1.2rem;padding-bottom:3rem}
.hero{padding:1.4rem;border-radius:20px;background:linear-gradient(125deg,#0b3b36,#167d68);color:white;margin-bottom:1rem}
.hero h1{color:white;font-size:2rem}.hero p{color:#e5fff6;font-size:1rem}
div.stButton>button{min-height:3rem;width:100%;border-radius:12px;font-weight:650}
div[data-testid="stMetric"]{border:1px solid rgba(128,128,128,.25);border-radius:14px;padding:12px}
@media(max-width:600px){.block-container{padding-left:1rem;padding-right:1rem}.hero h1{font-size:1.55rem}}
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🥜 Food Freshness Assistant</h1><p>Explore how food type and storage conditions may affect oxidation.</p></div>', unsafe_allow_html=True)
st.info("Follow the steps below. Choose your food, enter storage conditions, then view the information.")

@st.cache_data(ttl=3600, show_spinner=False)
def get_off_product(barcode):
    r=requests.get(f"https://world.openfoodfacts.org/api/v2/product/{barcode}.json",headers=OFF_HEADERS,timeout=20)
    r.raise_for_status()
    data=r.json()
    return data.get("product",{}) if data.get("status")==1 else None

@st.cache_data(ttl=1800, show_spinner=False)
def search_off_products(query):
    r=requests.get("https://world.openfoodfacts.org/cgi/search.pl",params={"search_terms":query,"search_simple":1,"action":"process","json":1,"page_size":8},headers=OFF_HEADERS,timeout=25)
    r.raise_for_status()
    return r.json().get("products",[])

@st.cache_data(ttl=86400, show_spinner=False)
def pubchem_molecular_weights():
    out={}
    for acid in ["Oleic acid","Linoleic acid","Palmitic acid"]:
        try:
            u=f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{acid}/property/MolecularWeight/JSON"
            r=requests.get(u,timeout=15); r.raise_for_status()
            out[acid]=r.json()["PropertyTable"]["Properties"][0]["MolecularWeight"]
        except Exception: out[acid]=None
    return out

def get_nutrition(product):
    n=product.get("nutriments") or {}
    keys={"Energy (kcal)":"energy-kcal_100g","Total fat (g)":"fat_100g","Saturated fat (g)":"saturated-fat_100g","Monounsaturated fat (g)":"monounsaturated-fat_100g","Polyunsaturated fat (g)":"polyunsaturated-fat_100g","Protein (g)":"proteins_100g"}
    return {k:n.get(v) for k,v in keys.items()}

def calculate_experimental_score(n,temperature,humidity,oxygen,light):
    pu=n.get("Polyunsaturated fat (g)"); mu=n.get("Monounsaturated fat (g)")
    if pu is None or mu is None:
        return None,["The food database does not provide both MUFA and PUFA values. Missing values have not been guessed."]
    score=float(pu)*.5+float(mu)*.2
    if temperature>30: score+=20
    if humidity>70: score+=10
    if oxygen>15: score+=20
    if light: score+=10
    return round(min(score,100),2),[]

def make_agent_answer(question,product,nutrition,conditions,score,warnings):
    key=os.getenv("GROQ_API_KEY","").strip()
    try: key=st.secrets.get("GROQ_API_KEY",key).strip()
    except Exception: pass
    if not key: return None,"AI helper is not connected. Add GROQ_API_KEY in Streamlit app Secrets. Product information still works."
    client=Groq(api_key=key)
    context={"product":{"name":product.get("product_name"),"brand":product.get("brands"),"barcode":product.get("code"),"nutrition_per_100g":nutrition},"storage_conditions":conditions,"experimental_score":score,"warnings":warnings}
    system="""You explain results for a student Rancidity Predictor prototype. Use only supplied context. Never invent missing fatty-acid values. The score is an unvalidated experimental heuristic, not measured rancidity, probability, food-safety verdict, or validated shelf life. Explain missing data clearly. Give cautious practical storage suggestions. Never claim food is safe to eat."""
    res=client.chat.completions.create(model=GROQ_MODEL,messages=[{"role":"system","content":system},{"role":"user","content":"Question: "+question+"\n\nProject data:\n"+str(context)}],temperature=.2,max_tokens=600)
    return res.choices[0].message.content,None

if "product" not in st.session_state: st.session_state.product=None
if "search_results" not in st.session_state: st.session_state.search_results=[]
if "ai_answer" not in st.session_state: st.session_state.ai_answer=None

st.markdown("### 1️⃣ Choose your food")
mode=st.radio("How would you like to find it?",["Search by food name","Enter barcode"],horizontal=True)
if mode=="Search by food name":
    q=st.text_input("Food name",value="roasted peanuts",placeholder="Example: roasted peanuts")
    if st.button("Search for food",type="primary"):
        try:
            with st.spinner("Finding food products..."):
                st.session_state.search_results=[p for p in search_off_products(q.strip()) if p.get("code")]
            if not st.session_state.search_results: st.warning("No matching products found. Try another name.")
        except Exception as e: st.error(f"Search failed: {e}")
else:
    bc=st.text_input("Barcode numbers",placeholder="Type the numbers below the barcode")
    if st.button("Find food",type="primary"):
        try:
            with st.spinner("Loading food information..."):
                st.session_state.product=get_off_product(bc.strip())
            st.session_state.search_results=[]; st.session_state.ai_answer=None
            if not st.session_state.product: st.warning("Product not found. Try searching by name.")
        except Exception as e: st.error(f"Could not load product: {e}")

if st.session_state.search_results:
    items=st.session_state.search_results
    labels=[f"{p.get('product_name') or 'Unnamed food'} · {p.get('brands') or 'Brand not listed'}" for p in items]
    idx=st.selectbox("Choose the matching food",range(len(items)),format_func=lambda i:labels[i])
    if st.button("Use this food",type="primary"):
        try:
            st.session_state.product=get_off_product(items[idx]["code"])
            st.session_state.search_results=[]; st.session_state.ai_answer=None
        except Exception as e: st.error(f"Could not load selected food: {e}")

st.markdown("### 2️⃣ Enter storage conditions")
st.caption("Enter what you know. These are your entries, not live sensor readings.")
with st.expander("Storage conditions",expanded=True):
    temperature=st.slider("🌡️ Temperature", -5,60,25,format="%d °C")
    humidity=st.slider("💧 Humidity",0,100,50,format="%d%%")
    oxygen=st.slider("🫧 Oxygen level",0,21,21,format="%d%%")
    light=st.toggle("☀️ Food is exposed to light",value=False)
    days=st.number_input("📅 Days in storage",0,730,10)

product=st.session_state.product
if product:
    nutrition=get_nutrition(product)
    conditions={"temperature_C":temperature,"relative_humidity_percent":humidity,"oxygen_percent":oxygen,"light_exposure":light,"storage_days":int(days)}
    st.markdown("### 3️⃣ Your food information")
    st.success(f"Food selected: **{product.get('product_name') or 'Unnamed food'}**")
    st.caption(f"Brand: {product.get('brands') or 'Not listed'} · Barcode: {product.get('code') or 'Not listed'} · Source: Open Food Facts")
    c1,c2=st.columns(2)
    fat=nutrition["Total fat (g)"]; sat=nutrition["Saturated fat (g)"]
    c1.metric("Total fat / 100 g",f"{fat} g" if fat is not None else "Not listed")
    c2.metric("Saturated fat / 100 g",f"{sat} g" if sat is not None else "Not listed")
    score,warnings=calculate_experimental_score(nutrition,temperature,humidity,oxygen,light)
    st.markdown("#### Experimental oxidation screening")
    if score is None:
        st.warning("A score cannot be calculated because some fatty-acid information is missing from the food database.")
    else:
        st.metric("Experimental score",f"{score} / 100"); st.progress(score/100)
        st.caption("This is an experimental project score, not a measured rancidity level.")
    for warning in warnings: st.info(warning)
    with st.expander("View nutrition details"):
        st.dataframe([{"Nutrient":k,"Amount per 100 g":v if v is not None else "Not available"} for k,v in nutrition.items()],use_container_width=True,hide_index=True)
    with st.expander("View storage details"):
        st.write(f"Temperature: **{temperature} °C**")
        st.write(f"Humidity: **{humidity}%**")
        st.write(f"Oxygen: **{oxygen}%**")
        st.write(f"Light exposure: **{'Yes' if light else 'No'}**")
        st.write(f"Storage duration: **{days} days**")
    with st.expander("Food science reference information"):
        st.write("PubChem molecular weights for oleic, linoleic and palmitic acids:")
        st.json(pubchem_molecular_weights())
        st.caption("Molecular weights do not show how much of each fatty acid is present in this food.")
    st.markdown("### 🤖 Ask the AI helper")
    question=st.text_area("What would you like to know?",value="Explain these results in simple words and suggest how I can store this food better.",height=100)
    if st.button("Get simple explanation",type="primary"):
        try:
            with st.spinner("Preparing a simple explanation..."):
                answer,error=make_agent_answer(question,product,nutrition,conditions,score,warnings)
            if error: st.warning(error)
            st.session_state.ai_answer=answer
        except Exception as e: st.error(f"AI helper couldn't respond: {e}")
    if st.session_state.ai_answer:
        st.markdown("#### 💬 Explanation")
        st.write(st.session_state.ai_answer)
else:
    st.info("Choose a food in Step 1. Its information will appear here.")

st.divider()
with st.expander("ℹ️ Important information"):
    st.write("This is an educational prototype. It estimates oxidation risk from available food and storage information. It does not test the food, measure rancidity, confirm food safety, or provide a validated shelf-life prediction. Database values may be missing or user-submitted.")
                     

    
                
     
