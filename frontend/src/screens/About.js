import React from "react";
import "../styles/About.css";

export default function About() {
  return (
    <div className="about arctic-about">
      
      <div className="about-inner">

        <h1>About the Creator</h1>
        <p className="tagline">
          Building AI to protect digital reality and online trust.
        </p>

        <div className="about-grid">
          
          {/* Developer Card */}
          <div className="about-card tilt-card">
            <h2>👤 Developer</h2>
            <p className="main">Sameer K B</p>
            <p className="sub">AI & Machine Learning Engineer</p>
            <p className="sub">Bachelor of Engineering — Information Science</p>
            <p className="sub">
              Works with deep learning, computer vision & web technologies to build
              real-world AI tools.
            </p>
            <p className="sub">Based in India</p>
          </div>

          {/* Mission Card */}
          <div className="about-card tilt-card">
            <h2>🎯 Mission</h2>
            <p className="goal">
              Designing advanced AI systems to detect deepfake content and prevent
              misinformation across the internet.
            </p>
            <p className="goal">
              Focused on cybersecurity + digital authenticity to ensure people can
              trust the content they see online.
            </p>
          </div>

        </div>
        <div className="contact-simple">
          <h2>Contact me</h2>
          <p>Email: <a href="mailto:sameerkb001@gmail.com">sameerkb001@gmail.com</a></p>
          <p>Instagram: <a href="https://instagram.com/sameer___kb" target="_blank">@sameer___kb</a></p>
        </div>


        <footer>© 2025 Authex AI — All Rights Reserved</footer>

      </div>

    </div>
  );
}
