import React from "react";
import { NavLink } from "react-router-dom";
import "../styles/Navbar.css";

export default function Navbar() {
  return (
    <nav className="nav-glass">
      <div className="brand">Authex AI</div>
      <div className="nav-links">
        <NavLink to="/" className="link">
          Home
        </NavLink>
        <NavLink to="/about" className="link">
          About
        </NavLink>
      </div>
    </nav>
  );
}
