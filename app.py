from pathlib import Path
import base64
import logging

import streamlit as st
from streamlit.components.v1 import declare_component

from tabulens import PageSelection, TableExtractionService


logger = logging.getLogger(__name__)


st.set_page_config(
    page_title="Tabulens — PDF to CSV",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.html(
    """
    <style>
      html, body, .stApp,
      [data-testid="stAppViewContainer"],
      [data-testid="stMain"] { background:#171b29 !important; }
      header[data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer { display:none; }
      [data-testid="stMainBlockContainer"] {
        width:100%; max-width:none; min-width:960px;
        padding:0 !important;
      }
      [data-testid="stElementContainer"], iframe { display:block; width:100%; }
    </style>
    """
)

tabulens_component = declare_component(
    "tabulens_workspace",
    path=Path(__file__).parent / "tabulens_component",
)


@st.cache_resource
def get_extraction_service() -> TableExtractionService:
    """Keep GPU models alive across extraction requests in this server process."""
    return TableExtractionService()

if "extraction_result" not in st.session_state:
    st.session_state.extraction_result = None
if "processed_request_id" not in st.session_state:
    st.session_state.processed_request_id = None

event = tabulens_component(
    result=st.session_state.extraction_result,
    key="tabulens-workspace",
)

if isinstance(event, dict) and event.get("action") == "dismiss_error":
    dismissed_request_id = str(event.get("request_id", ""))
    current_result = st.session_state.extraction_result or {}
    if current_result.get("_request_id") == dismissed_request_id:
        st.session_state.extraction_result = None
        st.rerun()

elif isinstance(event, dict) and event.get("action") == "extract":
    request_id = str(event.get("request_id", ""))
    if request_id and request_id != st.session_state.processed_request_id:
        st.session_state.processed_request_id = request_id
        try:
            encoded_pdf = str(event.get("pdf_base64", ""))
            pdf_bytes = base64.b64decode(encoded_pdf, validate=True)
            selection = PageSelection.from_payload(event.get("page_selection"))
            service = get_extraction_service()
            extraction_result = service.extract(
                pdf_bytes=pdf_bytes,
                filename=str(event.get("filename", "document.pdf")),
                selection=selection,
            )
            extraction_result["_request_id"] = request_id
            st.session_state.extraction_result = extraction_result
        except Exception as exc:
            # This is the final UI boundary. Catch errors even when Streamlit's
            # hot reload has recreated exception classes used by cached resources.
            logger.exception("Table extraction request %s failed", request_id)
            st.session_state.extraction_result = {
                "error": str(exc),
                "_request_id": request_id,
            }
        st.rerun()
