"""f1_loader.py - a small car circling a track while the app works (replaces st.spinner)."""
import streamlit as st
import streamlit.components.v1 as components

_HTML = """
<div style="font-family:system-ui,sans-serif;text-align:center;color:#888">
<svg viewBox="0 0 400 118" width="100%" height="104" xmlns="http://www.w3.org/2000/svg">
  <path id="track" d="M 70 22 H 330 A 38 38 0 0 1 330 98 H 70 A 38 38 0 0 1 70 22 Z"
        fill="none" stroke="#3a3a3a" stroke-width="24" stroke-linejoin="round"/>
  <path d="M 70 22 H 330 A 38 38 0 0 1 330 98 H 70 A 38 38 0 0 1 70 22 Z"
        fill="none" stroke="#ddd" stroke-width="1.5" stroke-dasharray="7 7"/>
  <rect x="196" y="10" width="4" height="24" fill="#fff" opacity=".9"/>  <!-- start / finish line -->
  <g>
    <rect x="-13" y="-6" width="3" height="12" fill="#222"/>            <!-- rear wing -->
    <rect x="-11" y="-3.6" width="22" height="7.2" rx="3" fill="#e10600"/>
    <circle cx="0" cy="0" r="2.2" fill="#111"/>                         <!-- cockpit -->
    <rect x="9" y="-6" width="3" height="12" fill="#222"/>              <!-- front wing -->
    <rect x="-8" y="-6.4" width="5" height="2.6" fill="#000"/><rect x="-8" y="3.8" width="5" height="2.6" fill="#000"/>
    <rect x="4" y="-6.4" width="5" height="2.6" fill="#000"/><rect x="4" y="3.8" width="5" height="2.6" fill="#000"/>
    <animateMotion dur="2.4s" repeatCount="indefinite" rotate="auto"><mpath href="#track"/></animateMotion>
  </g>
</svg>
<div style="font-size:13px;margin-top:-4px">__TEXT__</div>
</div>
"""


def show_loader(text: str = "Retrieving from the knowledge graph..."):
    """Returns a placeholder; call .empty() on it when the work is done."""
    ph = st.empty()
    with ph.container():
        components.html(_HTML.replace("__TEXT__", text), height=135)
    return ph