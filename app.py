import streamlit as st
import sympy as sp

st.title("Calculus Explorer")

expression = st.text_input("Enter f(x, y)")
if st.checkbox("Show surface"):
    if expression.strip():
        x_sym, y_sym, 
        st.write(expression)

