

import os
import base64
import re
from io import BytesIO

import requests
import streamlit as st
from groq import Groq
from PIL import Image
from supabase import create_client

# =========================================================
# CONFIGURATION
# =========================================================

APP_TITLE = "Rancidity Predictor AI"
OFF_HEADERS = {
    "User-Agent": "RancidityPredictor/2.0 (student project)"
}
GROQ_VISION_MODEL = "qwen/qwen3.8-27b"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🥜",
    layout="centered"
)

st.markdown("""
<style>
.block-container {
    max-width: 900px;
    padding-top: 1.1rem;
    padding-bottom: 3rem;
}
.hero {
    padding: 1.5rem;
    border-radius: 20px;
    background: linear-gradient(125deg,#0b3b36,#167d68);
    color: white;
    margin-bottom: 1rem;
}
.hero h1 {
    color: white;
    font-size: 2rem;
    margin-bottom: .35rem;
}
.hero p {
    color: #e5fff6;
    font-size: 1rem;
    margin: 0;
}
div.stButton > button {
    min-height: 3rem;
    width: 100%;
    border-radius: 12px;
    font-weight: 650;
}
div[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,.25);
    border-radius: 14px;
    padding: 12px;
}
div[data-testid="stFileUploader"] {
    border: 1px dashed rgba(40,150,110,.7);
    border-radius: 14px;
    padding: .5rem;
}
@media(max-width:600px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .hero h1 {
        font-size: 1.55rem;
    }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# SECRETS
# =========================================================

def secret(name):
    value = os.getenv(name, "")

    try:
        value = st.secrets.get(name, value)
    except Exception:
        pass

    return str(value).strip()


# =========================================================
# SUPABASE CONNECTION AND SESSION
# =========================================================

def supabase_client():
    url = secret("SUPABASE_URL")
    key = secret("SUPABASE_KEY")

    if not url or not key:
        st.error(
            "Missing SUPABASE_URL or SUPABASE_KEY. "
            "Check Streamlit App Settings → Secrets."
        )
        st.stop()

    client = create_client(url, key)

    access = st.session_state.get("sb_access")
    refresh = st.session_state.get("sb_refresh")

    if access and refresh:
        try:
            # Restore the user's Supabase authentication session.
            client.auth.set_session(access, refresh)

            # Explicitly attach the user's JWT to database requests.
            client.postgrest.auth(access)

            # Verify the authenticated user.
            verified = client.auth.get_user()

            if verified and verified.user:
                current_user = verified.user

                if current_user.id != st.session_state.get("sb_user", {}).get("id"):
                    raise Exception("Authenticated user does not match.")

                st.session_state["sb_user"] = {
                    "id": current_user.id,
                    "email": current_user.email or "",
                    "name": (
                        (getattr(current_user, "user_metadata", None) or {})
                        .get("full_name", "")
                    )
                }

                return client

        except Exception:
            for key_name in (
                "sb_access",
                "sb_refresh",
                "sb_user"
            ):
                st.session_state.pop(key_name, None)

    return client


def attach_user_token(client):
    """
    Attach the logged-in user's JWT to PostgREST requests.
    This allows Supabase RLS policies to identify auth.uid().
    """
    access = st.session_state.get("sb_access")

    if not access:
        raise Exception("Your login session has expired. Please log in again.")

    client.postgrest.auth(access)

    verified = client.auth.get_user()

    if not verified or not verified.user:
        raise Exception("Unable to verify your login. Please log in again.")

    expected_id = st.session_state.get("sb_user", {}).get("id")

    if verified.user.id != expected_id:
        raise Exception("User session mismatch. Please log in again.")

    return verified.user.id


def store_auth(response):
    session = getattr(response, "session", None)
    user = getattr(response, "user", None)

    if session:
        st.session_state["sb_access"] = session.access_token
        st.session_state["sb_refresh"] = session.refresh_token

    if user:
        metadata = getattr(user, "user_metadata", None) or {}

        st.session_state["sb_user"] = {
            "id": user.id,
            "email": user.email or "",
            "name": metadata.get("full_name", "")
        }


def logout(client):
    try:
        client.auth.sign_out()
    except Exception:
        pass

    for key_name in (
        "sb_access",
        "sb_refresh",
        "sb_user",
        "photo_report",
        "report_saved"
    ):
        st.session_state.pop(key_name, None)

    st.rerun()


# =========================================================
# LOGIN AND REGISTRATION
# =========================================================

def auth_page():

    st.markdown("""
    <div class="hero">
        <h1>🥜 Rancidity Predictor AI</h1>
        <p>Sign in to analyse food and save your reports.</p>
    </div>
    """, unsafe_allow_html=True)

    client = supabase_client()

    login_tab, signup_tab = st.tabs([
        "Login",
        "Create account"
    ])

    with login_tab:

        with st.form("login_form"):

            email = st.text_input("Email address")

            password = st.text_input(
                "Password",
                type="password"
            )

            submit = st.form_submit_button(
                "Login",
                type="primary",
                use_container_width=True
            )

        if submit:

            try:

                if not email.strip() or not password:
                    st.warning("Enter your email and password.")

                else:

                    response = client.auth.sign_in_with_password({
                        "email": email.strip(),
                        "password": password
                    })

                    store_auth(response)

                    if not response.session:
                        st.error(
                            "Login did not create a session. "
                            "Please check your email confirmation."
                        )
                    else:
                        st.rerun()

            except Exception as e:
                st.error(f"Login failed: {e}")

    with signup_tab:

        with st.form("signup_form"):

            name = st.text_input("Full name")

            new_email = st.text_input(
                "Email address",
                key="new_email"
            )

            new_password = st.text_input(
                "Password (at least 8 characters)",
                type="password"
            )

            confirm = st.text_input(
                "Confirm password",
                type="password"
            )

            create = st.form_submit_button(
                "Create account",
                type="primary",
                use_container_width=True
            )

        if create:

            if not name.strip() or not new_email.strip() or not new_password:
                st.warning("Complete all fields.")

            elif len(new_password) < 8:
                st.warning("Use at least 8 characters for your password.")

            elif new_password != confirm:
                st.warning("Passwords do not match.")

            else:

                try:

                    response = client.auth.sign_up({
                        "email": new_email.strip(),
                        "password": new_password,
                        "options": {
                            "data": {
                                "full_name": name.strip()
                            }
                        }
                    })

                    store_auth(response)

                    if getattr(response, "session", None):
                        st.success("Account created successfully.")
                        st.rerun()

                    else:
                        st.success(
                            "Account created! Check your email to confirm "
                            "your account, then log in."
                        )

                except Exception as e:
                    st.error(f"Registration failed: {e}")


# =========================================================
# OPEN FOOD FACTS
# =========================================================

@st.cache_data(ttl=3600, show_spinner=False)
def get_off_product(barcode):

    response = requests.get(
        f"https://world.openfoodfacts.org/api/v2/product/{barcode}.json",
        headers=OFF_HEADERS,
        timeout=20
    )

    response.raise_for_status()

    data = response.json()

    return (
        data.get("product", {})
        if data.get("status") == 1
        else None
    )


@st.cache_data(ttl=1800, show_spinner=False)
def search_off_products(query):

    response = requests.get(
        "https://world.openfoodfacts.org/cgi/search.pl",
        params={
            "search_terms": query,
            "search_simple": 1,
            "action": "process",
            "json": 1,
            "page_size": 8
        },
        headers=OFF_HEADERS,
        timeout=25
    )

    response.raise_for_status()

    return response.json().get("products", [])


def get_nutrition(product):

    nutrients = product.get("nutriments") or {}

    keys = {
        "Energy (kcal)": "energy-kcal_100g",
        "Total fat (g)": "fat_100g",
        "Saturated fat (g)": "saturated-fat_100g",
        "Monounsaturated fat (g)": "monounsaturated-fat_100g",
        "Polyunsaturated fat (g)": "polyunsaturated-fat_100g",
        "Protein (g)": "proteins_100g"
    }

    return {
        label: nutrients.get(key)
        for label, key in keys.items()
    }


# =========================================================
# EXPERIMENTAL OXIDATION SCREENING
# =========================================================

def experimental_score(
    nutrition,
    temperature,
    humidity,
    oxygen,
    light
):

    pufa = nutrition.get("Polyunsaturated fat (g)")
    mufa = nutrition.get("Monounsaturated fat (g)")

    if pufa is None or mufa is None:
        return None, (
            "Open Food Facts is missing MUFA or PUFA values. "
            "Missing values are not guessed."
        )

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


# =========================================================
# IMAGE PROCESSING
# =========================================================

def image_to_data_url(upload):

    image = Image.open(upload).convert("RGB")

    image.thumbnail((1200, 1200))

    buffer = BytesIO()

    image.save(
        buffer,
        format="JPEG",
        quality=85
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return "data:image/jpeg;base64," + encoded, image


# =========================================================
# GROQ AI PHOTO ANALYSIS
# =========================================================

def analyze_photos(food_url, storage_url, context):

    key = secret("GROQ_API_KEY")

    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is missing from Streamlit Secrets."
        )

    prompt = f"""
You are a concise food-storage analyst.
Examine both images and the supplied context.

FOOD PHOTO: identify the food and visible condition.
STORAGE PHOTO: identify only visible storage features.

User-provided information: {context}

Return ONLY these four short sections, under 90 words total:

### ⏳ Remaining Shelf Life

Give a cautious preliminary range in days only if credible
food-specific baseline, packaging/opening status and actual
storage history are available.

Otherwise write exactly:
Insufficient data for a reliable day estimate.

Never invent a number or derive days from appearance
or an oxidation score.

### Oxidation / Freshness Risk

Low / Moderate / High / Cannot determine (preliminary only).

### Main Reason

One brief sentence.

### Recommended Action

Two short practical storage suggestions.

Never infer exact temperature, humidity, oxygen, microbial safety
or chemical rancidity from photographs.

Do not declare food safe or unsafe.
"""

    client = Groq(api_key=key)

    result = client.chat.completions.create(
        model=GROQ_VISION_MODEL,

        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "text",
                        "text": "FOOD PHOTO:"
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": food_url
                        }
                    },
                    {
                        "type": "text",
                        "text": "STORAGE LOCATION PHOTO:"
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": storage_url
                        }
                    }
                ]
            }
        ],

        temperature=0.2,
        max_tokens=300
    )

    return result.choices[0].message.content or "No report generated."


# =========================================================
# REPORT SECTION EXTRACTION
# =========================================================

def section(report, heading):

    pattern = (
        rf"###\s*{re.escape(heading)}\s*\n"
        rf"(.*?)(?=\n###\s|\Z)"
    )

    match = re.search(
        pattern,
        report or "",
        re.I | re.S
    )

    return match.group(1).strip() if match else ""


# =========================================================
# SAVE REPORT TO SUPABASE
# =========================================================

def save_report(client, user_id, food_name, report):

    # Verify the current user and attach their JWT.
    authenticated_user_id = attach_user_token(client)

    if authenticated_user_id != user_id:
        raise Exception(
            "User session mismatch. Please log in again."
        )

    shelf = (
        section(report, "⏳ Remaining Shelf Life")
        or section(report, "Remaining Shelf Life")
    )

    data = {
        "user_id": authenticated_user_id,

        "food_name": (
            food_name or "Unidentified food"
        ),

        "shelf_life": (
            shelf or "Not determined"
        ),

        "oxidation_risk": (
            section(report, "Oxidation / Freshness Risk")
            or "Cannot determine"
        ),

        "reason": section(
            report,
            "Main Reason"
        ),

        "recommendation": (
            section(report, "Recommended Action")
            or report
        )
    }

    result = (
        client.table("analyses")
        .insert(data)
        .execute()
    )

    return result


# =========================================================
# ANALYSIS HISTORY
# =========================================================

def history_page(client, user_id):

    st.title("📚 Your analysis history")

    try:

        authenticated_user_id = attach_user_token(client)

        if authenticated_user_id != user_id:
            raise Exception("User session mismatch.")

        result = (
            client.table("analyses")
            .select(
                "id,food_name,shelf_life,oxidation_risk,"
                "reason,recommendation,created_at"
            )
            .eq("user_id", authenticated_user_id)
            .order("created_at", desc=True)
            .limit(30)
            .execute()
        )

        rows = result.data or []

        if not rows:
            st.info(
                "No saved analyses yet. Start your first analysis!"
            )

        for row in rows:

            title = (
                row.get("food_name")
                or "Food analysis"
            )

            date = str(
                row.get("created_at") or ""
            )[:10]

            with st.expander(f"{title} · {date}"):

                st.markdown(
                    "**⏳ Remaining shelf life:** "
                    + str(row.get("shelf_life") or "Not determined")
                )

                st.markdown(
                    "**Oxidation risk:** "
                    + str(row.get("oxidation_risk") or "Cannot determine")
                )

                if row.get("reason"):
                    st.markdown(
                        f"**Reason:** {row['reason']}"
                    )

                if row.get("recommendation"):
                    st.markdown(
                        f"**Recommendation:** {row['recommendation']}"
                    )

                if st.button(
                    "Delete report",
                    key=f"delete_{row['id']}"
                ):

                    attach_user_token(client)

                    (
                        client.table("analyses")
                        .delete()
                        .eq("id", row["id"])
                        .eq("user_id", authenticated_user_id)
                        .execute()
                    )

                    st.success("Report deleted.")

                    st.rerun()

    except Exception as e:
        st.error(f"Could not load history: {e}")


# =========================================================
# AUTHENTICATION GATE
# =========================================================

user = st.session_state.get("sb_user")

if not user:
    auth_page()
    st.stop()

sb = supabase_client()

# Recheck user after restoring the session.
user = st.session_state.get("sb_user")

if not user:
    st.warning("Your session expired. Please log in again.")
    st.stop()

user_id = user["id"]


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.write(
        f"Signed in: **{user.get('name') or user.get('email')}**"
    )

    page = st.radio(
        "Menu",
        [
            "New analysis",
            "My history"
        ]
    )

    if st.button("Log out"):
        logout(sb)


if page == "My history":

    history_page(sb, user_id)

    st.stop()


# =========================================================
# MAIN DASHBOARD
# =========================================================

st.markdown("""
<div class="hero">
    <h1>🥜 Rancidity Predictor AI</h1>
    <p>
        Upload food and storage photos for an AI-assisted
        screening report.
    </p>
</div>
""", unsafe_allow_html=True)

st.info(
    "Upload one food photo and one storage-place photo. "
    "Add measured readings if available."
)


# =========================================================
# UPLOAD PHOTOS
# =========================================================

st.markdown("### 1️⃣ Upload your pictures")

food_file = st.file_uploader(
    "📷 Picture 1 — Food",
    type=["jpg", "jpeg", "png"]
)

storage_file = st.file_uploader(
    "🏠 Picture 2 — Storage place",
    type=["jpg", "jpeg", "png"]
)

if food_file:
    st.image(
        food_file,
        caption="Food photo",
        use_container_width=True
    )

if storage_file:
    st.image(
        storage_file,
        caption="Storage-place photo",
        use_container_width=True
    )


# =========================================================
# FOOD AND STORAGE DETAILS
# =========================================================

st.markdown("### 2️⃣ Add details")

location_type = st.selectbox(
    "Where is the food stored?",
    [
        "Warehouse",
        "Room / pantry",
        "Refrigerator",
        "Retail shop",
        "Vehicle / transport",
        "Other / not sure"
    ]
)

product_name = st.text_input(
    "Food name (if known)",
    placeholder="Example: roasted peanuts"
)


# =========================================================
# MEASURED READINGS
# =========================================================

with st.expander("Measured storage readings (optional)"):

    st.caption(
        "Use actual thermometer or sensor readings. "
        "Do not estimate values from photographs."
    )

    has_temperature = st.checkbox(
        "I measured temperature"
    )

    temperature = st.number_input(
        "Temperature (°C)",
        min_value=-30.0,
        max_value=80.0,
        value=25.0,
        step=0.5
    )

    has_humidity = st.checkbox(
        "I measured humidity"
    )

    humidity = st.number_input(
        "Relative humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=50.0,
        step=1.0
    )

    has_oxygen = st.checkbox(
        "I measured oxygen"
    )

    oxygen = st.number_input(
        "Oxygen (%)",
        min_value=0.0,
        max_value=100.0,
        value=21.0,
        step=0.5
    )

    days_stored = st.number_input(
        "Days in storage (if known)",
        min_value=0,
        max_value=5000,
        value=0,
        step=1
    )

    light_exposure = st.selectbox(
        "Direct light exposure",
        [
            "Not sure",
            "Yes",
            "No"
        ]
    )


# =========================================================
# OPEN FOOD FACTS LOOKUP
# =========================================================

with st.expander("Optional: product nutrition data"):

    lookup_mode = st.radio(
        "Find product using",
        [
            "Product name",
            "Barcode"
        ],
        horizontal=True
    )

    if lookup_mode == "Product name":

        lookup_text = st.text_input(
            "Search food product",
            placeholder="Example: roasted peanuts",
            key="off_query"
        )

        if st.button("Search Open Food Facts"):

            try:

                st.session_state.off_results = [
                    product
                    for product in search_off_products(
                        lookup_text.strip()
                    )
                    if product.get("code")
                ]

                if not st.session_state.off_results:
                    st.warning("No matching products found.")

            except Exception as e:
                st.error(f"Product search failed: {e}")

    else:

        lookup_text = st.text_input(
            "Product barcode",
            key="off_barcode"
        )

        if st.button("Find barcode"):

            try:

                st.session_state.off_product = get_off_product(
                    lookup_text.strip()
                )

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

    labels = [
        f"{p.get('product_name') or 'Unnamed'} — "
        f"{p.get('brands') or 'Brand not listed'}"
        for p in choices
    ]

    selected = st.selectbox(
        "Choose product",
        range(len(choices)),
        format_func=lambda i: labels[i]
    )

    if st.button("Use selected product"):

        try:

            st.session_state.off_product = get_off_product(
                choices[selected]["code"]
            )

            st.session_state.off_results = []

        except Exception as e:
            st.error(f"Could not load selected product: {e}")


if st.session_state.off_product:

    product = st.session_state.off_product

    st.caption(
        "Nutrition source: Open Food Facts · "
        + str(product.get("product_name") or "Name not listed")
    )

    with st.expander("View nutrition details"):

        nutrition = get_nutrition(product)

        st.dataframe(
            [
                {
                    "Nutrient (per 100 g)": key,
                    "Value": (
                        value
                        if value is not None
                        else "Not available"
                    )
                }
                for key, value in nutrition.items()
            ],
            use_container_width=True,
            hide_index=True
        )


# =========================================================
# GENERATE AI REPORT AND SAVE
# =========================================================

st.markdown("### 3️⃣ Generate your report")

if st.button(
    "🔍 Analyse my food and storage",
    type="primary",
    disabled=not (food_file and storage_file)
):

    try:

        with st.spinner(
            "Analysing both pictures..."
        ):

            food_url, _ = image_to_data_url(food_file)

            storage_url, _ = image_to_data_url(storage_file)

            context = {
                "user_food_name": product_name or None,

                "selected_storage_type": location_type,

                "measured_temperature_C": (
                    temperature if has_temperature else None
                ),

                "measured_relative_humidity_percent": (
                    humidity if has_humidity else None
                ),

                "measured_oxygen_percent": (
                    oxygen if has_oxygen else None
                ),

                "days_stored": days_stored,

                "direct_light_exposure": light_exposure,

                "Open_Food_Facts_product": (
                    st.session_state.off_product or {}
                ).get("product_name"),

                "nutrition_per_100g": (
                    get_nutrition(st.session_state.off_product)
                    if st.session_state.off_product
                    else None
                )
            }

            # First generate the AI report.
            report = analyze_photos(
                food_url,
                storage_url,
                context
            )

            # Keep report visible even if database saving fails.
            st.session_state.photo_report = report
            st.session_state.report_saved = False

        # Save separately so an RLS error doesn't hide the report.
        try:

            save_report(
                sb,
                user_id,
                product_name,
                report
            )

            st.session_state.report_saved = True

            st.success("Analysis completed and saved to your history!")

        except Exception as save_error:

            st.error(
                "Your AI report was generated, but saving it failed: "
                + str(save_error)
            )

    except Exception as e:

        st.error(
            f"Could not complete photo analysis: {e}"
        )


# =========================================================
# DISPLAY REPORT
# =========================================================

if st.session_state.get("photo_report"):

    st.markdown("### ⏳ Remaining shelf life assessment")

    st.markdown(
        st.session_state.photo_report
    )

    if st.session_state.get("report_saved"):

        st.success(
            "✓ Report saved to your account history."
        )

    else:

        st.warning(
            "This report is not yet saved in your account history."
        )

    if st.session_state.off_product:

        nutrition = get_nutrition(
            st.session_state.off_product
        )

        if (
            has_temperature
            and has_humidity
            and has_oxygen
        ):

            score, reason = experimental_score(
                nutrition,
                temperature,
                humidity,
                oxygen,
                light_exposure == "Yes"
            )

        else:

            score, reason = (
                None,
                "Enter actual temperature, humidity and oxygen "
                "readings to calculate the experimental score."
            )

        with st.expander(
            "Experimental oxidation screening (optional)"
        ):

            if score is None:

                st.warning(reason)

            else:

                st.metric(
                    "Experimental screening score",
                    f"{score} / 100"
                )

                st.progress(score / 100)

            st.caption(
                "Unvalidated heuristic; not a shelf-life "
                "or food-safety measurement."
            )


# =========================================================
# SCIENTIFIC DISCLAIMER
# =========================================================

st.divider()

with st.expander("ℹ️ Important information"):

    st.write(
        "Photo analysis describes visible features only. "
        "A picture cannot confirm chemical rancidity, "
        "microbial contamination, food safety or remaining shelf life. "
        "Temperature, humidity and oxygen must come from actual "
        "measurements, not guesses from an image. "
        "This is an educational prototype."
    )

