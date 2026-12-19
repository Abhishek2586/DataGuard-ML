from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import streamlit as st

page = st.navigation({
    "Workflow": [
        st.Page("views/1_Start.py", title="Home", icon=":material/home:", default=True),
        st.Page("views/2_My_Dataset.py", title="Upload Dataset", icon=":material/cloud_upload:"),
        st.Page("views/3_Data_Check.py", title="Analyze Dataset", icon=":material/analytics:"),
        st.Page("views/4_Clean_and_Review.py", title="Review & Clean", icon=":material/verified_user:"),
        st.Page("views/5_Downloads.py", title="Results & Export", icon=":material/download:"),
    ],
    "Advanced": [
        st.Page("views/6_Research_and_Validation.py", title="Research & Validation", icon=":material/science:"),
        st.Page("views/7_History_and_Help.py", title="History & Help", icon=":material/history:"),
    ],
})
page.run()
