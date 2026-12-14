"""Christmas × Sunset-Coral Liquid Wave Login & Register CCv2 component for HOSE Analytics.

Features:
- Full-bleed Sunset-Coral Christmas backdrop with gentle drifting snow (zero strobing).
- 60fps organic liquid-wave SVG curtain transition between Login and Register.
- Secure email/password registration & sign-in (zero hardcoded demo bypass).
- Real OAuth 2.0 buttons for Google, Facebook, and Discord (with guided setup modal when keys aren't configured yet).
- Terms of Service & Privacy Policy modal.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any
import streamlit as st

_AUTH_HTML = """
<div class="auth-stage">
  <!-- Subtle ambient holiday snowfall (calm drift, zero flicker) -->
  <div class="snow-layer" aria-hidden="true">
    <span class="flake" style="left:6%;  width:5px; height:5px; animation-duration:13s; animation-delay:-2s;  opacity:.42;"></span>
    <span class="flake" style="left:14%; width:7px; height:7px; animation-duration:16s; animation-delay:-7s;  opacity:.30;"></span>
    <span class="flake" style="left:23%; width:4px; height:4px; animation-duration:12s; animation-delay:-5s;  opacity:.48;"></span>
    <span class="flake" style="left:34%; width:6px; height:6px; animation-duration:17s; animation-delay:-11s; opacity:.28;"></span>
    <span class="flake" style="left:46%; width:5px; height:5px; animation-duration:14s; animation-delay:-3s;  opacity:.38;"></span>
    <span class="flake" style="left:58%; width:7px; height:7px; animation-duration:18s; animation-delay:-9s;  opacity:.30;"></span>
    <span class="flake" style="left:69%; width:4px; height:4px; animation-duration:12s; animation-delay:-6s;  opacity:.46;"></span>
    <span class="flake" style="left:79%; width:6px; height:6px; animation-duration:15s; animation-delay:-1s;  opacity:.34;"></span>
    <span class="flake" style="left:88%; width:5px; height:5px; animation-duration:14s; animation-delay:-8s;  opacity:.42;"></span>
    <span class="flake" style="left:94%; width:7px; height:7px; animation-duration:19s; animation-delay:-4s;  opacity:.26;"></span>
  </div>

  <div class="auth-lang-bar" role="group" aria-label="Language">
    <button type="button" class="lang-btn active" data-lang="vi">Tiếng Việt</button>
    <button type="button" class="lang-btn" data-lang="en">English</button>
  </div>

  <div class="auth-card" id="authCard">
    <!-- Liquid White Curtain SVG (organic wave morph left <-> right) -->
    <svg class="wave-svg" id="waveSvg" viewBox="0 0 1000 650" preserveAspectRatio="none" aria-hidden="true">
      <defs>
        <filter id="waveShadow" x="-10%" y="-10%" width="120%" height="120%">
          <feDropShadow dx="0" dy="8" stdDeviation="14" flood-color="#7A1D08" flood-opacity="0.20" />
        </filter>
      </defs>
      <path id="wavePath" fill="#FFFFFF" filter="url(#waveShadow)"></path>
    </svg>

    <!-- REGISTER FORM (LEFT HALF) -->
    <section class="form-pane pane-register pane-hidden" id="paneRegister" aria-label="Đăng ký tài khoản">
      <div class="form-inner">
        <div class="form-kicker" translate="no">HOSE ANALYTICS · GIÁNG SINH 2026</div>
        <h2 class="form-title" id="regTitle">Đăng ký</h2>
        <p class="form-sub" id="regSub">Tạo tài khoản cá nhân để truy cập không gian phân tích HOSE.</p>

        <div class="auth-alert" id="regAlert" role="alert" hidden></div>

        <form id="registerForm" novalidate>
          <div class="field">
            <label for="regFullName" id="lblRegName">Họ và tên</label>
            <input id="regFullName" type="text" autocomplete="name" placeholder="Nguyễn Văn A" required />
          </div>

          <div class="field">
            <label for="regEmail" id="lblRegEmail">Địa chỉ email</label>
            <input id="regEmail" type="email" autocomplete="email" placeholder="ten@domain.com" required />
          </div>

          <div class="field">
            <label for="regPassword" id="lblRegPw">Mật khẩu</label>
            <div class="pw-wrap">
              <input id="regPassword" type="password" autocomplete="new-password" placeholder="Tối thiểu 8 ký tự" minlength="8" required />
              <button type="button" class="pw-eye" data-target="regPassword" aria-label="Hiện hoặc ẩn mật khẩu">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/></svg>
              </button>
            </div>
          </div>

          <button type="submit" class="btn-submit" id="btnRegister">Tạo tài khoản</button>
        </form>

        <div class="social-divider"><span id="regSocialDiv">Hoặc đăng ký nhanh với</span></div>
        <div class="social-row">
          <button type="button" class="btn-social" data-provider="google" title="Đăng nhập bằng Google">
            <svg width="17" height="17" viewBox="0 0 24 24" aria-hidden="true">
              <path fill="#EA4335" d="M12 10.2v3.9h5.4c-.2 1.3-1.5 3.9-5.4 3.9-3.2 0-5.9-2.7-5.9-6s2.7-6 5.9-6c1.8 0 3.1.8 3.8 1.5l2.6-2.5C16.7 3.4 14.6 2.5 12 2.5 6.8 2.5 2.5 6.8 2.5 12S6.8 21.5 12 21.5c6.9 0 9.1-4.8 9.1-7.3 0-.5-.1-.9-.1-1.3H12z"/>
              <path fill="#34A853" d="M3.6 7.4l3.2 2.3C7.7 7.6 9.7 6 12 6c1.8 0 3.1.8 3.8 1.5l2.6-2.5C16.7 3.4 14.6 2.5 12 2.5 8.3 2.5 5.1 4.6 3.6 7.4z"/>
              <path fill="#FBBC05" d="M12 21.5c2.5 0 4.6-.8 6.2-2.2l-2.9-2.3c-.8.6-1.8 1-3.3 1-2.5 0-4.6-1.7-5.4-4l-3.2 2.5c1.5 3 4.7 5 8.6 5z"/>
              <path fill="#4285F4" d="M21.1 14.2c.1-.5.1-.9.1-1.3H12v3.9h5.4c-.3 1.4-1.1 2.4-2.1 3.1l2.9 2.3c1.8-1.6 2.9-4.1 2.9-8z"/>
            </svg>
            <span translate="no">Google</span>
          </button>
          <button type="button" class="btn-social" data-provider="facebook" title="Đăng nhập bằng Facebook">
            <svg width="17" height="17" viewBox="0 0 24 24" aria-hidden="true">
              <path fill="#1877F2" d="M22 12.06C22 6.5 17.52 2 12 2S2 6.5 2 12.06c0 5.02 3.66 9.18 8.44 9.94v-7.03H7.9v-2.91h2.54V9.85c0-2.52 1.49-3.91 3.78-3.91 1.09 0 2.24.2 2.24.2v2.47h-1.26c-1.24 0-1.63.78-1.63 1.57v1.88h2.78l-.44 2.91h-2.34V22c4.78-.76 8.43-4.92 8.43-9.94z"/>
            </svg>
            <span translate="no">Facebook</span>
          </button>
          <button type="button" class="btn-social" data-provider="discord" title="Đăng nhập bằng Discord">
            <svg width="17" height="17" viewBox="0 0 24 24" aria-hidden="true">
              <path fill="#5865F2" d="M20.32 4.37a19.8 19.8 0 0 0-4.89-1.52.07.07 0 0 0-.08.04c-.21.38-.44.87-.61 1.25a18.27 18.27 0 0 0-5.49 0 12.6 12.6 0 0 0-.62-1.25.08.08 0 0 0-.08-.04A19.74 19.74 0 0 0 3.67 4.37a.07.07 0 0 0-.03.03C.53 9.05-.32 13.58.1 18.06a.08.08 0 0 0 .03.06 19.9 19.9 0 0 0 5.99 3.03.08.08 0 0 0 .08-.03c.46-.63.87-1.3 1.22-2a.08.08 0 0 0-.04-.11 13.1 13.1 0 0 1-1.87-.89.08.08 0 0 1-.01-.13c.13-.09.25-.19.37-.29a.07.07 0 0 1 .08-.01c3.93 1.79 8.18 1.79 12.06 0a.07.07 0 0 1 .08.01c.12.1.25.2.37.29a.08.08 0 0 1-.01.13c-.6.35-1.22.65-1.87.89a.08.08 0 0 0-.04.11c.36.7.77 1.37 1.22 2a.08.08 0 0 0 .08.03 19.83 19.83 0 0 0 6-3.03.08.08 0 0 0 .03-.06c.5-5.18-.84-9.68-3.55-13.66a.06.06 0 0 0-.03-.03ZM8.02 15.33c-1.18 0-2.16-1.08-2.16-2.42 0-1.33.96-2.42 2.16-2.42 1.21 0 2.18 1.1 2.16 2.42 0 1.34-.96 2.42-2.16 2.42Zm7.97 0c-1.18 0-2.16-1.08-2.16-2.42 0-1.33.96-2.42 2.16-2.42 1.21 0 2.18 1.1 2.16 2.42 0 1.34-.95 2.42-2.16 2.42Z"/>
            </svg>
            <span translate="no">Discord</span>
          </button>
        </div>

        <div class="switch-row">
          <span id="regHaveAcct">Đã có tài khoản?</span>
          <button type="button" class="btn-link" id="goLogin">Đăng nhập</button>
        </div>

        <div class="legal-row">
          <button type="button" class="legal-link" id="regTerms" data-modal="terms">Điều khoản sử dụng</button>
          <span>·</span>
          <button type="button" class="legal-link" id="regPrivacy" data-modal="privacy">Chính sách bảo mật</button>
        </div>
      </div>
    </section>

    <!-- LOGIN FORM (RIGHT HALF) -->
    <section class="form-pane pane-login" id="paneLogin" aria-label="Đăng nhập">
      <div class="form-inner">
        <div class="form-kicker" translate="no">HOSE ANALYTICS · GIÁNG SINH 2026</div>
        <h2 class="form-title" id="loginTitle">Đăng nhập</h2>
        <p class="form-sub" id="loginSub">Đăng nhập tài khoản của bạn để tiếp tục phân tích &amp; mô phỏng HOSE.</p>

        <div class="auth-alert" id="loginAlert" role="alert" hidden></div>
        <div class="auth-success" id="loginNotice" role="status" hidden></div>

        <form id="loginForm" novalidate>
          <div class="field">
            <label for="loginUsername" id="lblLoginUser">Tên đăng nhập hoặc Email</label>
            <input id="loginUsername" type="text" autocomplete="username" placeholder="Nhập tên đăng nhập hoặc email" required />
          </div>

          <div class="field">
            <label for="loginPassword" id="lblLoginPw">Mật khẩu</label>
            <div class="pw-wrap">
              <input id="loginPassword" type="password" autocomplete="current-password" placeholder="Nhập mật khẩu của bạn" required />
              <button type="button" class="pw-eye" data-target="loginPassword" aria-label="Hiện hoặc ẩn mật khẩu">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/></svg>
              </button>
            </div>
          </div>

          <div class="forgot-row">
            <button type="button" class="btn-link" id="openForgotBtn">Quên mật khẩu?</button>
          </div>

          <button type="submit" class="btn-submit" id="btnLogin">Đăng nhập</button>
        </form>

        <div class="social-divider"><span id="loginSocialDiv">Hoặc đăng nhập với</span></div>
        <div class="social-row">
          <button type="button" class="btn-social" data-provider="google" title="Đăng nhập bằng Google">
            <svg width="17" height="17" viewBox="0 0 24 24" aria-hidden="true">
              <path fill="#EA4335" d="M12 10.2v3.9h5.4c-.2 1.3-1.5 3.9-5.4 3.9-3.2 0-5.9-2.7-5.9-6s2.7-6 5.9-6c1.8 0 3.1.8 3.8 1.5l2.6-2.5C16.7 3.4 14.6 2.5 12 2.5 6.8 2.5 2.5 6.8 2.5 12S6.8 21.5 12 21.5c6.9 0 9.1-4.8 9.1-7.3 0-.5-.1-.9-.1-1.3H12z"/>
              <path fill="#34A853" d="M3.6 7.4l3.2 2.3C7.7 7.6 9.7 6 12 6c1.8 0 3.1.8 3.8 1.5l2.6-2.5C16.7 3.4 14.6 2.5 12 2.5 8.3 2.5 5.1 4.6 3.6 7.4z"/>
              <path fill="#FBBC05" d="M12 21.5c2.5 0 4.6-.8 6.2-2.2l-2.9-2.3c-.8.6-1.8 1-3.3 1-2.5 0-4.6-1.7-5.4-4l-3.2 2.5c1.5 3 4.7 5 8.6 5z"/>
              <path fill="#4285F4" d="M21.1 14.2c.1-.5.1-.9.1-1.3H12v3.9h5.4c-.3 1.4-1.1 2.4-2.1 3.1l2.9 2.3c1.8-1.6 2.9-4.1 2.9-8z"/>
            </svg>
            <span translate="no">Google</span>
          </button>
          <button type="button" class="btn-social" data-provider="facebook" title="Đăng nhập bằng Facebook">
            <svg width="17" height="17" viewBox="0 0 24 24" aria-hidden="true">
              <path fill="#1877F2" d="M22 12.06C22 6.5 17.52 2 12 2S2 6.5 2 12.06c0 5.02 3.66 9.18 8.44 9.94v-7.03H7.9v-2.91h2.54V9.85c0-2.52 1.49-3.91 3.78-3.91 1.09 0 2.24.2 2.24.2v2.47h-1.26c-1.24 0-1.63.78-1.63 1.57v1.88h2.78l-.44 2.91h-2.34V22c4.78-.76 8.43-4.92 8.43-9.94z"/>
            </svg>
            <span translate="no">Facebook</span>
          </button>
          <button type="button" class="btn-social" data-provider="discord" title="Đăng nhập bằng Discord">
            <svg width="17" height="17" viewBox="0 0 24 24" aria-hidden="true">
              <path fill="#5865F2" d="M20.32 4.37a19.8 19.8 0 0 0-4.89-1.52.07.07 0 0 0-.08.04c-.21.38-.44.87-.61 1.25a18.27 18.27 0 0 0-5.49 0 12.6 12.6 0 0 0-.62-1.25.08.08 0 0 0-.08-.04A19.74 19.74 0 0 0 3.67 4.37a.07.07 0 0 0-.03.03C.53 9.05-.32 13.58.1 18.06a.08.08 0 0 0 .03.06 19.9 19.9 0 0 0 5.99 3.03.08.08 0 0 0 .08-.03c.46-.63.87-1.3 1.22-2a.08.08 0 0 0-.04-.11 13.1 13.1 0 0 1-1.87-.89.08.08 0 0 1-.01-.13c.13-.09.25-.19.37-.29a.07.07 0 0 1 .08-.01c3.93 1.79 8.18 1.79 12.06 0a.07.07 0 0 1 .08.01c.12.1.25.2.37.29a.08.08 0 0 1-.01.13c-.6.35-1.22.65-1.87.89a.08.08 0 0 0-.04.11c.36.7.77 1.37 1.22 2a.08.08 0 0 0 .08.03 19.83 19.83 0 0 0 6-3.03.08.08 0 0 0 .03-.06c.5-5.18-.84-9.68-3.55-13.66a.06.06 0 0 0-.03-.03ZM8.02 15.33c-1.18 0-2.16-1.08-2.16-2.42 0-1.33.96-2.42 2.16-2.42 1.21 0 2.18 1.1 2.16 2.42 0 1.34-.96 2.42-2.16 2.42Zm7.97 0c-1.18 0-2.16-1.08-2.16-2.42 0-1.33.96-2.42 2.16-2.42 1.21 0 2.18 1.1 2.16 2.42 0 1.34-.95 2.42-2.16 2.42Z"/>
            </svg>
            <span translate="no">Discord</span>
          </button>
        </div>

        <div class="switch-row">
          <span id="loginNoAcct">Chưa có tài khoản?</span>
          <button type="button" class="btn-link" id="goRegister">Đăng ký ngay</button>
        </div>

        <div class="legal-row">
          <button type="button" class="legal-link" id="loginTerms" data-modal="terms">Điều khoản sử dụng</button>
          <span>·</span>
          <button type="button" class="legal-link" id="loginPrivacy" data-modal="privacy">Chính sách bảo mật</button>
        </div>
      </div>
    </section>

    <!-- WHITE CHRISTMAS × HOSE ANALYTICS ILLUSTRATION SHOWCASE -->
    <aside class="art-pane" id="artPane" aria-hidden="true">
      <div class="art-brand">
        <div class="art-logo">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
            <path d="M3 17l6-6 4 4 8-8"/>
            <path d="M17 7h4v4"/>
          </svg>
        </div>
        <div>
          <div class="art-brand-name" translate="no">HOSE Analytics</div>
          <div class="art-brand-sub">PHÂN TÍCH &amp; MÔ PHỎNG GIÁNG SINH</div>
        </div>
      </div>

      <!-- Bespoke Warm-Coral Christmas × HOSE FinTech Illustration -->
      <div class="art-scene">
        <svg viewBox="0 0 380 300" fill="none" xmlns="http://www.w3.org/2000/svg" class="scene-svg">
          <!-- Soft warm holiday halo & snowy hills -->
          <circle cx="190" cy="148" r="118" fill="#FFF4EE" />
          <circle cx="294" cy="70" r="34" fill="#FFE4D6" opacity="0.72" />
          <circle cx="76" cy="96" r="24" fill="#ECFDF5" opacity="0.88" />

          <!-- Subtle falling snowflakes inside illustration -->
          <g fill="#FDBA9F" opacity="0.75">
            <circle cx="88" cy="52" r="3" />
            <circle cx="136" cy="36" r="2.2" />
            <circle cx="256" cy="44" r="3.2" />
            <circle cx="318" cy="118" r="2.6" />
            <circle cx="62" cy="154" r="2.6" />
            <circle cx="292" cy="176" r="2.2" />
          </g>
          <g stroke="#F15A29" stroke-width="1.4" stroke-linecap="round" opacity="0.45">
            <path d="M110 74v10M105 79h10" />
            <path d="M276 92v8M272 96h8" />
          </g>

          <!-- Snowy winter hill ground -->
          <ellipse cx="192" cy="248" rx="146" ry="26" fill="#F8FAFC" />
          <ellipse cx="192" cy="246" rx="134" ry="20" fill="#FFF1EC" opacity="0.65" />

          <!-- Tree trunk -->
          <rect x="179" y="210" width="24" height="32" rx="6" fill="#7C3F23" />

          <!-- Layered Emerald Pine Tree -->
          <path d="M191 124 L268 218 C271 222 268 227 263 227 L119 227 C114 227 111 222 114 218 Z" fill="#0F7B4D" />
          <path d="M191 88 L254 170 C257 174 254 179 249 179 L133 179 C128 179 125 174 128 170 Z" fill="#12945D" />
          <path d="M191 56 L238 122 C241 126 238 131 233 131 L149 131 C144 131 141 126 144 122 Z" fill="#18AC6E" />

          <!-- Warm gold garland ribbons across tree -->
          <path d="M154 118 Q191 134 229 116" stroke="#FCD34D" stroke-width="2.6" stroke-linecap="round" fill="none" />
          <path d="M138 164 Q191 185 245 162" stroke="#FCD34D" stroke-width="2.6" stroke-linecap="round" fill="none" />
          <path d="M126 208 Q191 230 258 206" stroke="#FCD34D" stroke-width="2.6" stroke-linecap="round" fill="none" />

          <!-- Sunset-Coral & Warm Gold Ornaments -->
          <circle cx="176" cy="108" r="6.5" fill="#F15A29" stroke="#FFFFFF" stroke-width="1.5" />
          <circle cx="208" cy="116" r="5.5" fill="#F59E0B" stroke="#FFFFFF" stroke-width="1.4" />
          <circle cx="160" cy="156" r="7" fill="#FF6D3F" stroke="#FFFFFF" stroke-width="1.5" />
          <circle cx="195" cy="166" r="6" fill="#FFFFFF" stroke="#FFD4C6" stroke-width="1.4" />
          <circle cx="224" cy="154" r="7" fill="#F15A29" stroke="#FFFFFF" stroke-width="1.5" />
          <circle cx="148" cy="202" r="7.5" fill="#F59E0B" stroke="#FFFFFF" stroke-width="1.5" />
          <circle cx="186" cy="212" r="7" fill="#F15A29" stroke="#FFFFFF" stroke-width="1.5" />
          <circle cx="232" cy="204" r="7.5" fill="#FF6D3F" stroke="#FFFFFF" stroke-width="1.5" />

          <!-- Shining Golden Star Topper -->
          <path d="M191 28 L196 42 L211 42 L199 51 L203 65 L191 56 L179 65 L183 51 L171 42 L186 42 Z"
                fill="#F59E0B" stroke="#FEF3C7" stroke-width="1.8" stroke-linejoin="round" />

          <!-- Gift Box 1 (Left - Sunset Coral with Gold Ribbon) -->
          <g>
            <rect x="92" y="210" width="46" height="38" rx="8" fill="#F15A29" />
            <rect x="88" y="203" width="54" height="12" rx="5" fill="#FF6D3F" />
            <rect x="111" y="203" width="8" height="45" fill="#FCD34D" />
            <path d="M115 203 C106 193, 98 197, 105 203 C110 203, 120 203, 125 203 C132 197, 124 193, 115 203 Z" fill="#F59E0B" />
          </g>

          <!-- Gift Box 2 (Right - Obsidian with Coral Ribbon) -->
          <g>
            <rect x="242" y="214" width="44" height="34" rx="8" fill="#14151A" />
            <rect x="239" y="207" width="50" height="11" rx="5" fill="#27272A" />
            <rect x="260" y="207" width="8" height="41" fill="#F15A29" />
            <path d="M264 207 C256 198, 249 201, 255 207 C260 207, 268 207, 273 207 C279 201, 272 198, 264 207 Z" fill="#FF6D3F" />
          </g>

          <!-- Gift Box 3 (Front Center - Soft Cream with Coral Ribbon) -->
          <g>
            <rect x="150" y="226" width="36" height="26" rx="7" fill="#FFFFFF" stroke="#FFD4C6" stroke-width="1.5" />
            <rect x="165" y="226" width="6" height="26" fill="#F15A29" />
            <rect x="150" y="236" width="36" height="6" fill="#F15A29" />
          </g>

          <!-- Floating Festive HOSE Mini-Chart Badge (Top-Right) -->
          <g class="float-slow">
            <rect x="244" y="54" width="114" height="58" rx="15" fill="#FFFFFF" stroke="#F1E4DF" stroke-width="1.6" />
            <text x="258" y="72" fill="#14151A" font-family="Inter, sans-serif" font-size="9.5" font-weight="750">HOSE · Noel</text>
            <rect x="315" y="61" width="34" height="15" rx="7.5" fill="#ECFDF5" />
            <text x="332" y="71.5" text-anchor="middle" fill="#059669" font-family="Inter, sans-serif" font-size="8.5" font-weight="750">+7.0%</text>
            <path d="M258 98 L274 92 L288 95 L306 84 L322 86 L342 76" stroke="#F15A29" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" fill="none" />
            <circle cx="342" cy="76" r="3.5" fill="#F15A29" stroke="#FFFFFF" stroke-width="1.5" />
          </g>

          <!-- Cozy Snowman Accent (Left) -->
          <g class="float-delayed">
            <circle cx="62" cy="222" r="15" fill="#FFFFFF" stroke="#E8EAF0" stroke-width="1.5" />
            <circle cx="62" cy="200" r="10.5" fill="#FFFFFF" stroke="#E8EAF0" stroke-width="1.5" />
            <!-- Coral scarf -->
            <rect x="52" y="207" width="20" height="4.5" rx="2.2" fill="#F15A29" />
            <rect x="65" y="210" width="4.5" height="9" rx="2" fill="#F15A29" />
            <!-- Eyes & carrot nose -->
            <circle cx="58.5" cy="198" r="1.4" fill="#14151A" />
            <circle cx="65.5" cy="198" r="1.4" fill="#14151A" />
            <path d="M62 200 L68 202 L62 203 Z" fill="#F59E0B" />
            <!-- Mini Santa Hat -->
            <path d="M53 192 C55 182, 67 180, 72 191 Z" fill="#F15A29" />
            <rect x="51.5" y="190" width="21" height="4" rx="2" fill="#FFFFFF" stroke="#ECEEF3" stroke-width="1" />
            <circle cx="72" cy="187" r="2.8" fill="#FFFFFF" stroke="#ECEEF3" stroke-width="1" />
          </g>
        </svg>
      </div>

      <div class="art-footer">
        <div class="art-headline" id="artHeadline">Giáng sinh an lành cùng HOSE Analytics</div>
        <div class="art-desc" id="artDesc">43 mã cổ phiếu HOSE · Mô hình dự báo ML · Giao dịch giả lập chuẩn T+2 &amp; lô 100 cp.</div>
      </div>
    </aside>

    <!-- MODAL (Terms / Privacy / OAuth Provider Setup Guide) -->
    <div class="modal-backdrop" id="legalModal" hidden>
      <div class="modal-box" role="dialog" aria-modal="true" aria-labelledby="modalTitle">
        <div class="modal-head">
          <h3 id="modalTitle">Điều khoản sử dụng</h3>
          <button type="button" class="modal-close" id="modalClose" aria-label="Đóng">✕</button>
        </div>
        <div class="modal-body" id="modalBody"></div>
        <div class="modal-foot">
          <button type="button" class="btn-modal-ok" id="modalOk">Đã hiểu</button>
        </div>
      </div>
    </div>

    <!-- FORGOT PASSWORD MODAL -->
    <div class="modal-backdrop" id="forgotModal" hidden>
      <div class="modal-box" role="dialog" aria-modal="true" aria-labelledby="forgotTitle">
        <div class="modal-head">
          <h3 id="forgotTitle">Khôi phục mật khẩu</h3>
          <button type="button" class="modal-close" id="forgotClose" aria-label="Close">✕</button>
        </div>
        <div class="modal-body">
          <p id="forgotDesc" style="margin-top:0;">Nhập email đã đăng ký để yêu cầu mã khôi phục mật khẩu (nếu máy chủ đã cấu hình SMTP).</p>
          <div class="field">
            <label for="forgotEmail" id="lblForgotEmail">Địa chỉ email</label>
            <input id="forgotEmail" type="email" placeholder="ten@domain.com" />
          </div>
          <div style="display:flex;justify-content:flex-end;margin-bottom:10px;">
            <button type="button" class="btn-modal-ok" id="btnSendReset">Gửi mã khôi phục</button>
          </div>
          <div class="field">
            <label for="forgotCode" id="lblForgotCode">Mã xác nhận (6 chữ số)</label>
            <input id="forgotCode" type="text" placeholder="123456" />
          </div>
          <div class="field">
            <label for="forgotNewPw" id="lblForgotNewPw">Mật khẩu mới</label>
            <input id="forgotNewPw" type="password" placeholder="Tối thiểu 8 ký tự" minlength="8" />
          </div>
        </div>
        <div class="modal-foot">
          <button type="button" class="btn-modal-ok" id="btnConfirmReset">Đặt lại mật khẩu</button>
        </div>
      </div>
    </div>
  </div>
</div>
"""

_AUTH_CSS = """
:host {
  display: block;
  width: 100%;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  -webkit-font-smoothing: antialiased;
}
* {
  box-sizing: border-box;
}
.auth-stage {
  position: relative;
  overflow: hidden;
  min-height: 100vh;
  width: 100%;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 28px 18px;
  background:
    radial-gradient(660px 380px at 14% 12%, rgba(255, 178, 136, 0.30), transparent 65%),
    radial-gradient(720px 440px at 88% 88%, rgba(154, 30, 8, 0.36), transparent 65%),
    linear-gradient(135deg, #FF7043 0%, #E64D22 52%, #C93514 100%);
}

/* Gentle falling holiday snow */
.snow-layer {
  position: absolute;
  inset: 0;
  pointer-events: none;
  overflow: hidden;
  z-index: 0;
}
@keyframes snowDrift {
  0% { transform: translate3d(0, -20px, 0); }
  50% { transform: translate3d(18px, 50vh, 0); }
  100% { transform: translate3d(-10px, 105vh, 0); }
}
.flake {
  position: absolute;
  top: -12px;
  border-radius: 50%;
  background: #FFFFFF;
  animation: snowDrift linear infinite;
}

.auth-card {
  position: relative;
  z-index: 1;
  width: 100%;
  max-width: 980px;
  min-height: 635px;
  border-radius: 28px;
  overflow: hidden;
  background: linear-gradient(145deg, #E54D22 0%, #D94119 52%, #C53312 100%);
  box-shadow: 0 32px 76px -18px rgba(96, 20, 4, 0.48), 0 0 0 1px rgba(255, 255, 255, 0.18);
  display: grid;
  grid-template-columns: 1fr 1fr;
}

/* Liquid SVG curtain sits over background, behind active form & illustration */
.wave-svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  z-index: 2;
  pointer-events: none;
}

/* Form Panes */
.form-pane {
  position: relative;
  z-index: 3;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 36px 44px;
  color: #FFFFFF;
  transition: opacity 0.36s ease, transform 0.42s cubic-bezier(0.22, 1, 0.36, 1);
}
.form-inner {
  width: 100%;
  max-width: 348px;
}
.form-kicker {
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  color: rgba(255, 255, 255, 0.82);
  margin-bottom: 6px;
}
.form-title {
  margin: 0;
  font-size: 30px;
  font-weight: 800;
  letter-spacing: -0.03em;
  color: #FFFFFF;
}
.form-sub {
  margin: 6px 0 20px;
  font-size: 13.5px;
  line-height: 1.45;
  color: rgba(255, 255, 255, 0.86);
}
.auth-alert {
  margin-bottom: 14px;
  padding: 10px 13px;
  border-radius: 12px;
  background: rgba(20, 21, 26, 0.32);
  border: 1px solid rgba(255, 255, 255, 0.32);
  color: #FFFFFF;
  font-size: 12.5px;
  line-height: 1.4;
  backdrop-filter: blur(6px);
}
.field {
  margin-bottom: 13px;
}
.field label {
  display: block;
  font-size: 12.5px;
  font-weight: 600;
  color: rgba(255, 255, 255, 0.94);
  margin-bottom: 5px;
}
.field input {
  width: 100%;
  height: 43px;
  padding: 0 14px;
  border-radius: 12px;
  border: 1.5px solid rgba(255, 255, 255, 0.34);
  background: rgba(255, 255, 255, 0.14);
  color: #FFFFFF;
  font-size: 14px;
  font-family: inherit;
  outline: none;
  transition: background 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
}
.field input::placeholder {
  color: rgba(255, 255, 255, 0.64);
}
.field input:focus {
  background: rgba(255, 255, 255, 0.22);
  border-color: #FFFFFF;
  box-shadow: 0 0 0 3px rgba(255, 255, 255, 0.18);
}
.pw-wrap {
  position: relative;
}
.pw-wrap input {
  padding-right: 42px;
}
.pw-eye {
  position: absolute;
  right: 8px;
  top: 50%;
  transform: translateY(-50%);
  width: 30px;
  height: 30px;
  border: 0;
  border-radius: 8px;
  background: transparent;
  color: rgba(255, 255, 255, 0.84);
  cursor: pointer;
  display: grid;
  place-items: center;
  transition: background 0.15s ease, color 0.15s ease;
}
.pw-eye:hover {
  background: rgba(255, 255, 255, 0.16);
  color: #FFFFFF;
}
.btn-submit {
  width: 100%;
  height: 44px;
  margin-top: 8px;
  border: 0;
  border-radius: 999px;
  background: #FFFFFF;
  color: #D94119;
  font-size: 14.5px;
  font-weight: 750;
  font-family: inherit;
  cursor: pointer;
  box-shadow: 0 10px 24px -8px rgba(105, 22, 4, 0.45);
  transition: transform 0.16s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.16s ease, background 0.16s ease;
}
.btn-submit:hover {
  background: #FFF6F2;
  transform: translateY(-1.5px);
  box-shadow: 0 14px 28px -8px rgba(105, 22, 4, 0.52);
}
.btn-submit:active {
  transform: translateY(0);
}
.btn-submit:disabled {
  opacity: 0.72;
  cursor: wait;
}

/* Social Login Divider & Google / Facebook / Discord Buttons */
.social-divider {
  display: flex;
  align-items: center;
  gap: 10px;
  margin: 18px 0 12px;
  font-size: 11.5px;
  color: rgba(255, 255, 255, 0.78);
}
.social-divider::before,
.social-divider::after {
  content: "";
  flex: 1;
  height: 1px;
  background: rgba(255, 255, 255, 0.24);
}
.social-row {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
}
.btn-social {
  height: 40px;
  border-radius: 12px;
  border: 1px solid rgba(255, 255, 255, 0.28);
  background: rgba(255, 255, 255, 0.96);
  color: #14151A;
  font-size: 12.5px;
  font-weight: 650;
  font-family: inherit;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  cursor: pointer;
  box-shadow: 0 4px 12px -4px rgba(105, 22, 4, 0.30);
  transition: transform 0.16s cubic-bezier(0.22, 1, 0.36, 1), background 0.15s ease, box-shadow 0.15s ease;
}
.btn-social:hover {
  background: #FFFFFF;
  transform: translateY(-1.5px);
  box-shadow: 0 8px 18px -4px rgba(105, 22, 4, 0.38);
}
.btn-social:active {
  transform: translateY(0);
}

.switch-row {
  margin-top: 16px;
  text-align: center;
  font-size: 13px;
  color: rgba(255, 255, 255, 0.86);
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
}
.btn-link {
  border: 0;
  background: transparent;
  color: #FFFFFF;
  font-size: 13.5px;
  font-weight: 750;
  font-family: inherit;
  cursor: pointer;
  text-decoration: underline;
  text-underline-offset: 3px;
  padding: 2px 4px;
}
.btn-link:hover {
  opacity: 0.85;
}
.legal-row {
  margin-top: 12px;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  font-size: 11.5px;
  color: rgba(255, 255, 255, 0.72);
}
.legal-link {
  border: 0;
  background: transparent;
  color: rgba(255, 255, 255, 0.82);
  font-size: 11.5px;
  font-family: inherit;
  cursor: pointer;
  padding: 0;
}
.legal-link:hover {
  color: #FFFFFF;
  text-decoration: underline;
}

.pane-hidden {
  opacity: 0 !important;
  pointer-events: none !important;
  transform: translateY(10px) scale(0.985);
}

/* Illustration Panel sitting on top of the White Liquid Curtain */
.art-pane {
  position: absolute;
  top: 0;
  bottom: 0;
  left: 0;
  width: 48%;
  z-index: 4;
  padding: 32px 34px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  pointer-events: none;
  transition: transform 0.72s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.35s ease;
}
.art-pane.on-right {
  transform: translateX(108.3%);
}
.art-brand {
  display: flex;
  align-items: center;
  gap: 11px;
}
.art-logo {
  width: 38px;
  height: 38px;
  border-radius: 12px;
  background: linear-gradient(135deg, #FF6D3F 0%, #E03E1A 100%);
  color: #FFFFFF;
  display: grid;
  place-items: center;
  box-shadow: 0 8px 18px -5px rgba(241, 90, 41, 0.45);
}
.art-brand-name {
  font-size: 16px;
  font-weight: 800;
  color: #14151A;
  letter-spacing: -0.025em;
  line-height: 1.15;
}
.art-brand-sub {
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: #F15A29;
  margin-top: 2px;
}
.art-scene {
  display: flex;
  align-items: center;
  justify-content: center;
  flex: 1;
  padding: 6px 0;
}
.scene-svg {
  width: 100%;
  max-width: 356px;
  height: auto;
}
@keyframes floatGentle {
  0%, 100% { transform: translateY(0px); }
  50% { transform: translateY(-5px); }
}
.float-slow {
  animation: floatGentle 4.8s ease-in-out infinite;
}
.float-delayed {
  animation: floatGentle 4.8s ease-in-out 1.5s infinite;
}
.art-footer {
  text-align: left;
}
.art-headline {
  font-size: 16px;
  font-weight: 750;
  color: #14151A;
  letter-spacing: -0.02em;
}
.art-desc {
  margin-top: 4px;
  font-size: 12.5px;
  line-height: 1.5;
  color: #64748B;
}

/* Modal overlay */
.modal-backdrop {
  position: absolute;
  inset: 0;
  z-index: 20;
  background: rgba(20, 21, 26, 0.56);
  backdrop-filter: blur(6px);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 20px;
}
.modal-backdrop[hidden] {
  display: none !important;
}
.modal-box {
  width: 100%;
  max-width: 480px;
  background: #FFFFFF;
  color: #14151A;
  border-radius: 20px;
  padding: 22px 24px;
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.34);
}
.modal-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 12px;
}
.modal-head h3 {
  margin: 0;
  font-size: 17px;
  font-weight: 750;
  color: #14151A;
}
.modal-close {
  border: 0;
  background: #F4F5F8;
  color: #475569;
  width: 30px;
  height: 30px;
  border-radius: 50%;
  cursor: pointer;
  font-weight: 700;
}
.modal-body {
  font-size: 13.5px;
  line-height: 1.6;
  color: #475569;
}
.modal-body pre {
  background: #F4F5F8;
  border: 1px solid #E8EAF0;
  border-radius: 10px;
  padding: 10px 12px;
  font-size: 12px;
  color: #14151A;
  overflow-x: auto;
  margin: 10px 0;
  font-family: 'JetBrains Mono', monospace;
}
.modal-foot {
  margin-top: 16px;
  display: flex;
  justify-content: flex-end;
}
.btn-modal-ok {
  border: 0;
  border-radius: 999px;
  padding: 8px 20px;
  background: linear-gradient(135deg, #FF6D3F, #E5471D);
  color: #FFFFFF;
  font-size: 13px;
  font-weight: 650;
  font-family: inherit;
  cursor: pointer;
}
.auth-lang-bar {
  position: absolute;
  top: 18px;
  right: 22px;
  z-index: 20;
  display: inline-flex;
  gap: 4px;
  padding: 4px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.22);
  backdrop-filter: blur(8px);
  border: 1px solid rgba(255, 255, 255, 0.32);
}
.lang-btn {
  border: 0;
  border-radius: 999px;
  padding: 5px 12px;
  font-size: 12px;
  font-weight: 650;
  font-family: inherit;
  color: #FFFFFF;
  background: transparent;
  cursor: pointer;
  transition: background 0.16s ease, color 0.16s ease;
}
.lang-btn.active {
  background: #FFFFFF;
  color: #D83B18;
}
.forgot-row {
  display: flex;
  justify-content: flex-end;
  margin: -4px 0 10px;
}
.auth-success {
  margin-bottom: 12px;
  padding: 9px 12px;
  border-radius: 10px;
  background: #ECFDF5;
  border: 1px solid #A7F3D0;
  color: #047857;
  font-size: 12.5px;
  line-height: 1.45;
}

@media (max-width: 800px) {
  .auth-card {
    grid-template-columns: 1fr;
    min-height: 580px;
  }
  .wave-svg, .art-pane {
    display: none;
  }
  .pane-hidden {
    display: none !important;
  }
  .form-pane {
    padding: 32px 24px;
  }
}
"""

_AUTH_JS = """
const INSTANCES = new WeakMap();

function makeRowOffsets(n) {
  const a = Math.random() * Math.PI * 2;
  const b = Math.random() * Math.PI * 2;
  const c = Math.random() * Math.PI * 2;
  const raw = Array.from({ length: n }, (_, i) => {
    const t = i / (n - 1);
    return Math.sin(t * 2.7 + a) * 0.48 + Math.sin(t * 5.2 + b) * 0.28 + Math.sin(t * 8.1 + c) * 0.16;
  });
  const mn = Math.min(...raw);
  const mx = Math.max(...raw);
  const span = mx - mn || 1;
  return raw.map((v) => ((v - mn) / span) * 0.42);
}

function easeInOutCubic(t) {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

function buildWavePath(progress, dir, offsets) {
  const W = 1000;
  const H = 650;
  const N = offsets.length;
  const baseLeft = 515;
  const baseRight = 485;

  const atLeftRest = (dir === 1 && progress <= 0.001) || (dir === -1 && progress >= 0.999);
  const atRightRest = (dir === 1 && progress >= 0.999) || (dir === -1 && progress <= 0.001);
  if (atLeftRest) {
    return `M 0,0 L 500,0 C 562,160 562,490 500,${H} L 0,${H} Z`;
  }
  if (atRightRest) {
    return `M 500,0 L ${W},0 L ${W},${H} L 500,${H} C 438,490 438,160 500,0 Z`;
  }

  const pts = [];
  for (let i = 0; i < N; i++) {
    const y = (i / (N - 1)) * H;
    const localDelay = offsets[i];
    const pRow = Math.max(0, Math.min(1, (progress - localDelay * 0.45) / (1 - 0.45 * 0.42)));
    const e = easeInOutCubic(pRow);
    const midWave = Math.sin(e * Math.PI);

    if (dir === 1) {
      const rightEdge = baseLeft + (W - baseLeft) * Math.min(1, e * 1.48) + midWave * 56;
      const leftEdge = baseRight * Math.max(0, (e - 0.26) / 0.74) - midWave * 42;
      pts.push({ y, leftEdge: Math.max(0, Math.min(W, leftEdge)), rightEdge: Math.max(0, Math.min(W, rightEdge)) });
    } else {
      const leftEdge = baseRight * (1 - Math.min(1, e * 1.48)) - midWave * 56;
      const rightEdge = baseLeft + (W - baseLeft) * (1 - Math.max(0, (e - 0.26) / 0.74)) + midWave * 42;
      pts.push({ y, leftEdge: Math.max(0, Math.min(W, leftEdge)), rightEdge: Math.max(0, Math.min(W, rightEdge)) });
    }
  }

  let d = `M ${pts[0].leftEdge.toFixed(1)},0 L ${pts[0].rightEdge.toFixed(1)},0 `;
  for (let i = 1; i < N; i++) {
    const prev = pts[i - 1];
    const curr = pts[i];
    const my = ((prev.y + curr.y) / 2).toFixed(1);
    d += `Q ${prev.rightEdge.toFixed(1)},${my} ${curr.rightEdge.toFixed(1)},${curr.y.toFixed(1)} `;
  }
  d += `L ${pts[N - 1].leftEdge.toFixed(1)},${H} `;
  for (let i = N - 2; i >= 0; i--) {
    const prev = pts[i + 1];
    const curr = pts[i];
    const my = ((prev.y + curr.y) / 2).toFixed(1);
    d += `Q ${prev.leftEdge.toFixed(1)},${my} ${curr.leftEdge.toFixed(1)},${curr.y.toFixed(1)} `;
  }
  d += "Z";
  return d;
}

const LEGAL_CONTENT = {
  terms: {
    title: "Điều khoản sử dụng",
    html: `
      <p><b>HOSE Analytics</b> là nền tảng nghiên cứu định lượng, phân tích dữ liệu lịch sử và mô phỏng giao dịch (Paper Trading).</p>
      <p>• Mọi chỉ báo kỹ thuật, kết quả phân cụm, dự báo mô hình học máy và sổ lệnh giả lập chỉ phục vụ mục đích học tập &amp; nghiên cứu.</p>
      <p>• Ứng dụng không kết nối trực tiếp tới công ty chứng khoán, không nhận tiền thật và không đưa ra khuyến nghị đầu tư.</p>
    `,
  },
  privacy: {
    title: "Chính sách bảo mật",
    html: `
      <p>Thông tin tài khoản của bạn được lưu an toàn cục bộ trong cơ sở dữ liệu SQLite (<code>data/hose_analytics.db</code>).</p>
      <p>• Mật khẩu được băm bằng thuật toán <b>PBKDF2-HMAC-SHA256</b> với muối ngẫu nhiên riêng cho từng tài khoản.</p>
      <p>• Đăng nhập mạng xã hội sử dụng luồng <b>OAuth 2.0</b> tiêu chuẩn; ứng dụng không bao giờ lưu mật khẩu Google, Facebook hay Discord của bạn.</p>
    `,
  },
};

const OAUTH_GUIDE = {
  google: {
    label: "Google",
    console: "Google Cloud Console → APIs & Services → Credentials → OAuth 2.0 Client ID",
    section: `[oauth]\nredirect_uri = "http://localhost:8501"\n\n[oauth.google]\nclient_id = "YOUR_GOOGLE_CLIENT_ID"\nclient_secret = "YOUR_GOOGLE_CLIENT_SECRET"`,
  },
  facebook: {
    label: "Facebook",
    console: "Meta for Developers → App Settings → Facebook Login → Valid OAuth Redirect URIs",
    section: `[oauth]\nredirect_uri = "http://localhost:8501"\n\n[oauth.facebook]\nclient_id = "YOUR_FACEBOOK_APP_ID"\nclient_secret = "YOUR_FACEBOOK_APP_SECRET"`,
  },
  discord: {
    label: "Discord",
    console: "Discord Developer Portal → Applications → OAuth2 → Redirects",
    section: `[oauth]\nredirect_uri = "http://localhost:8501"\n\n[oauth.discord]\nclient_id = "YOUR_DISCORD_CLIENT_ID"\nclient_secret = "YOUR_DISCORD_CLIENT_SECRET"`,
  },
};

const AUTH_I18N = {
  vi: {
    loginTitle: "Đăng nhập",
    loginSub: "Đăng nhập tài khoản của bạn để tiếp tục phân tích & mô phỏng HOSE.",
    lblLoginUser: "Tên đăng nhập hoặc Email",
    phLoginUser: "Nhập tên đăng nhập hoặc email",
    lblLoginPw: "Mật khẩu",
    phLoginPw: "Nhập mật khẩu của bạn",
    forgotBtn: "Quên mật khẩu?",
    btnLogin: "Đăng nhập",
    btnLoginWait: "Đang xác thực...",
    loginSocialDiv: "Hoặc đăng nhập với",
    loginNoAcct: "Chưa có tài khoản?",
    goRegister: "Đăng ký ngay",
    regTitle: "Đăng ký",
    regSub: "Tạo tài khoản cá nhân để truy cập không gian phân tích HOSE.",
    lblRegName: "Họ và tên",
    phRegName: "Nguyễn Văn A",
    lblRegEmail: "Địa chỉ email",
    phRegEmail: "ten@domain.com",
    lblRegPw: "Mật khẩu",
    phRegPw: "Tối thiểu 8 ký tự",
    btnRegister: "Tạo tài khoản",
    btnRegWait: "Đang tạo tài khoản...",
    regSocialDiv: "Hoặc đăng ký nhanh với",
    regHaveAcct: "Đã có tài khoản?",
    goLogin: "Đăng nhập",
    terms: "Điều khoản sử dụng",
    privacy: "Chính sách bảo mật",
    ok: "Đã hiểu",
    artRegHead: "Chào mùa lễ hội cùng không gian nghiên cứu mới",
    artLoginHead: "Giáng sinh an lành cùng HOSE Analytics",
    artRegDesc: "Đăng ký tài khoản bảo mật riêng của bạn để mở khóa phân tích 43 mã HOSE và Paper Trading.",
    artLoginDesc: "43 mã cổ phiếu HOSE · Mô hình dự báo ML · Giao dịch giả lập chuẩn T+2 & lô 100 cp.",
    errMissingCred: "Vui lòng nhập đầy đủ tên đăng nhập (hoặc email) và mật khẩu.",
    errNameShort: "Họ và tên cần ít nhất 2 ký tự.",
    errEmailBad: "Vui lòng nhập địa chỉ email hợp lệ.",
    errPwShort: "Mật khẩu cần tối thiểu 8 ký tự.",
    forgotTitle: "Khôi phục mật khẩu",
    forgotDesc: "Nhập email đã đăng ký để yêu cầu mã khôi phục mật khẩu (nếu máy chủ đã cấu hình SMTP).",
    lblForgotEmail: "Địa chỉ email",
    btnSendReset: "Gửi mã khôi phục",
    lblForgotCode: "Mã xác nhận (6 chữ số)",
    lblForgotNewPw: "Mật khẩu mới",
    btnConfirmReset: "Đặt lại mật khẩu",
  },
  en: {
    loginTitle: "Sign in",
    loginSub: "Sign in to access HOSE quantitative research & market prediction simulator.",
    lblLoginUser: "Username or Email",
    phLoginUser: "Enter username or email",
    lblLoginPw: "Password",
    phLoginPw: "Enter your password",
    forgotBtn: "Forgot password?",
    btnLogin: "Sign in",
    btnLoginWait: "Signing in...",
    loginSocialDiv: "Or sign in with",
    loginNoAcct: "Don't have an account?",
    goRegister: "Sign up",
    regTitle: "Create account",
    regSub: "Create a personal account to unlock 43 HOSE analytics & Paper Trading.",
    lblRegName: "Full name",
    phRegName: "John Doe",
    lblRegEmail: "Email address",
    phRegEmail: "name@domain.com",
    lblRegPw: "Password",
    phRegPw: "At least 8 characters",
    btnRegister: "Create account",
    btnRegWait: "Creating account...",
    regSocialDiv: "Or continue with",
    regHaveAcct: "Already have an account?",
    goLogin: "Sign in",
    terms: "Terms of Service",
    privacy: "Privacy Policy",
    ok: "Got it",
    artRegHead: "Join the modern HOSE research workspace",
    artLoginHead: "Season's Greetings from HOSE Analytics",
    artRegDesc: "Create your isolated account for 43 HOSE stocks, ML clustering, and Paper Trading.",
    artLoginDesc: "43 HOSE stocks · ML Clustering & Forecasting · Virtual Paper Trading Simulator.",
    errMissingCred: "Please enter both your username (or email) and password.",
    errNameShort: "Full name must be at least 2 characters.",
    errEmailBad: "Please enter a valid email address.",
    errPwShort: "Password must be at least 8 characters.",
    forgotTitle: "Reset password",
    forgotDesc: "Enter your registered email to request a recovery code (when SMTP is configured).",
    lblForgotEmail: "Email address",
    btnSendReset: "Send recovery code",
    lblForgotCode: "6-digit recovery code",
    lblForgotNewPw: "New password",
    btnConfirmReset: "Reset password",
  },
};

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;

  let state = INSTANCES.get(parentElement);
  const wavePath = parentElement.querySelector("#wavePath");
  const paneLogin = parentElement.querySelector("#paneLogin");
  const paneRegister = parentElement.querySelector("#paneRegister");
  const artPane = parentElement.querySelector("#artPane");
  const artHeadline = parentElement.querySelector("#artHeadline");
  const artDesc = parentElement.querySelector("#artDesc");
  const loginForm = parentElement.querySelector("#loginForm");
  const registerForm = parentElement.querySelector("#registerForm");
  const loginAlert = parentElement.querySelector("#loginAlert");
  const loginNotice = parentElement.querySelector("#loginNotice");
  const regAlert = parentElement.querySelector("#regAlert");
  const legalModal = parentElement.querySelector("#legalModal");
  const forgotModal = parentElement.querySelector("#forgotModal");
  const modalTitle = parentElement.querySelector("#modalTitle");
  const modalBody = parentElement.querySelector("#modalBody");

  if (!wavePath || !paneLogin || !paneRegister || !artPane) return;

  const oauthUrls = (data && data.oauth_urls) || {};
  let activeLang = (data && data.language === "en") ? "en" : "vi";

  const applyLanguage = (lang) => {
    activeLang = lang === "en" ? "en" : "vi";
    const dict = AUTH_I18N[activeLang];
    const setTxt = (id, txt) => { const el = parentElement.querySelector("#" + id); if (el) el.textContent = txt; };
    const setPh = (id, txt) => { const el = parentElement.querySelector("#" + id); if (el) el.placeholder = txt; };
    setTxt("loginTitle", dict.loginTitle);
    setTxt("loginSub", dict.loginSub);
    setTxt("lblLoginUser", dict.lblLoginUser);
    setPh("loginUsername", dict.phLoginUser);
    setTxt("lblLoginPw", dict.lblLoginPw);
    setPh("loginPassword", dict.phLoginPw);
    setTxt("openForgotBtn", dict.forgotBtn);
    setTxt("btnLogin", dict.btnLogin);
    setTxt("loginSocialDiv", dict.loginSocialDiv);
    setTxt("loginNoAcct", dict.loginNoAcct);
    setTxt("goRegister", dict.goRegister);
    setTxt("regTitle", dict.regTitle);
    setTxt("regSub", dict.regSub);
    setTxt("lblRegName", dict.lblRegName);
    setPh("regFullName", dict.phRegName);
    setTxt("lblRegEmail", dict.lblRegEmail);
    setPh("regEmail", dict.phRegEmail);
    setTxt("lblRegPw", dict.lblRegPw);
    setPh("regPassword", dict.phRegPw);
    setTxt("btnRegister", dict.btnRegister);
    setTxt("regSocialDiv", dict.regSocialDiv);
    setTxt("regHaveAcct", dict.regHaveAcct);
    setTxt("goLogin", dict.goLogin);
    setTxt("regTerms", dict.terms);
    setTxt("loginTerms", dict.terms);
    setTxt("regPrivacy", dict.privacy);
    setTxt("loginPrivacy", dict.privacy);
    setTxt("modalOk", dict.ok);
    setTxt("forgotTitle", dict.forgotTitle);
    setTxt("forgotDesc", dict.forgotDesc);
    setTxt("lblForgotEmail", dict.lblForgotEmail);
    setTxt("btnSendReset", dict.btnSendReset);
    setTxt("lblForgotCode", dict.lblForgotCode);
    setTxt("lblForgotNewPw", dict.lblForgotNewPw);
    setTxt("btnConfirmReset", dict.btnConfirmReset);

    parentElement.querySelectorAll(".lang-btn").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-lang") === activeLang);
    });
    const isReg = state ? state.mode === "register" : false;
    if (artHeadline && artDesc) {
      artHeadline.textContent = isReg ? dict.artRegHead : dict.artLoginHead;
      artDesc.textContent = isReg ? dict.artRegDesc : dict.artLoginDesc;
    }
  };

  const applyModeStatic = (mode) => {
    const isReg = mode === "register";
    const dict = AUTH_I18N[activeLang];
    wavePath.setAttribute("d", buildWavePath(isReg ? 1 : 0, 1, makeRowOffsets(14)));
    paneLogin.classList.toggle("pane-hidden", isReg);
    paneRegister.classList.toggle("pane-hidden", !isReg);
    artPane.classList.toggle("on-right", isReg);
    if (artHeadline && artDesc) {
      artHeadline.textContent = isReg ? dict.artRegHead : dict.artLoginHead;
      artDesc.textContent = isReg ? dict.artRegDesc : dict.artLoginDesc;
    }
  };

  if (!state) {
    state = {
      mode: (data && data.mode) === "register" ? "register" : "login",
      animId: null,
      animating: false,
    };
    INSTANCES.set(parentElement, state);
    applyModeStatic(state.mode);
  }
  applyLanguage(activeLang);

  parentElement.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.onclick = () => {
      const nextLang = btn.getAttribute("data-lang") === "en" ? "en" : "vi";
      applyLanguage(nextLang);
      setTriggerValue("action", { type: "set_language", language: nextLang, nonce: Date.now() });
    };
  });

  const animateToMode = (targetMode) => {
    if (state.mode === targetMode || state.animating) return;
    if (state.animId) cancelAnimationFrame(state.animId);
    state.animating = true;
    const toReg = targetMode === "register";
    const dir = toReg ? 1 : -1;
    const offsets = makeRowOffsets(16);
    const duration = 760;
    const start = performance.now();

    paneLogin.classList.add("pane-hidden");
    paneRegister.classList.add("pane-hidden");
    artPane.style.opacity = "0";

    const tick = (now) => {
      const rawT = Math.min(1, (now - start) / duration);
      wavePath.setAttribute("d", buildWavePath(rawT, dir, offsets));

      if (rawT >= 0.45 && artPane.classList.contains("on-right") !== toReg) {
        artPane.classList.toggle("on-right", toReg);
        const dict = AUTH_I18N[activeLang];
        if (artHeadline && artDesc) {
          artHeadline.textContent = toReg ? dict.artRegHead : dict.artLoginHead;
          artDesc.textContent = toReg ? dict.artRegDesc : dict.artLoginDesc;
        }
      }

      if (rawT < 1) {
        state.animId = requestAnimationFrame(tick);
      } else {
        state.mode = targetMode;
        state.animating = false;
        state.animId = null;
        applyModeStatic(targetMode);
        artPane.style.opacity = "1";
      }
    };
    state.animId = requestAnimationFrame(tick);
  };

  // Sync error & notice messages from Python
  const serverErr = (data && data.error) ? String(data.error) : "";
  const serverNotice = (data && data.notice) ? String(data.notice) : "";
  const serverMode = (data && data.mode) === "register" ? "register" : "login";
  if (loginNotice) {
    if (serverNotice) {
      loginNotice.textContent = serverNotice;
      loginNotice.hidden = false;
    } else {
      loginNotice.hidden = true;
    }
  }
  if (serverErr) {
    if (serverMode !== state.mode && !state.animating) {
      state.mode = serverMode;
      applyModeStatic(serverMode);
    }
    if (serverMode === "register") {
      regAlert.textContent = serverErr;
      regAlert.hidden = false;
      loginAlert.hidden = true;
    } else {
      loginAlert.textContent = serverErr;
      loginAlert.hidden = false;
      regAlert.hidden = true;
    }
  } else {
    loginAlert.hidden = true;
    regAlert.hidden = true;
  }

  const btnLogin = parentElement.querySelector("#btnLogin");
  const btnRegister = parentElement.querySelector("#btnRegister");
  if (btnLogin) { btnLogin.disabled = false; btnLogin.textContent = AUTH_I18N[activeLang].btnLogin; }
  if (btnRegister) { btnRegister.disabled = false; btnRegister.textContent = AUTH_I18N[activeLang].btnRegister; }

  const goRegister = parentElement.querySelector("#goRegister");
  const goLogin = parentElement.querySelector("#goLogin");
  if (goRegister) {
    goRegister.onclick = () => {
      loginAlert.hidden = true;
      regAlert.hidden = true;
      animateToMode("register");
    };
  }
  if (goLogin) {
    goLogin.onclick = () => {
      loginAlert.hidden = true;
      regAlert.hidden = true;
      animateToMode("login");
    };
  }

  // Forgot password modal actions
  const openForgotBtn = parentElement.querySelector("#openForgotBtn");
  const forgotClose = parentElement.querySelector("#forgotClose");
  const btnSendReset = parentElement.querySelector("#btnSendReset");
  const btnConfirmReset = parentElement.querySelector("#btnConfirmReset");
  if (openForgotBtn && forgotModal) {
    openForgotBtn.onclick = () => { forgotModal.hidden = false; };
  }
  if (forgotClose && forgotModal) {
    forgotClose.onclick = () => { forgotModal.hidden = true; };
  }
  if (forgotModal) {
    forgotModal.onclick = (e) => { if (e.target === forgotModal) forgotModal.hidden = true; };
  }
  if (btnSendReset) {
    btnSendReset.onclick = () => {
      const email = (parentElement.querySelector("#forgotEmail")?.value || "").trim();
      if (forgotModal) forgotModal.hidden = true;
      setTriggerValue("action", { type: "forgot_request", email, nonce: Date.now() });
    };
  }
  if (btnConfirmReset) {
    btnConfirmReset.onclick = () => {
      const email = (parentElement.querySelector("#forgotEmail")?.value || "").trim();
      const code = (parentElement.querySelector("#forgotCode")?.value || "").trim();
      const new_password = parentElement.querySelector("#forgotNewPw")?.value || "";
      if (forgotModal) forgotModal.hidden = true;
      setTriggerValue("action", { type: "forgot_confirm", email, code, new_password, nonce: Date.now() });
    };
  }

  // Password eye toggles
  parentElement.querySelectorAll(".pw-eye").forEach((eyeBtn) => {
    eyeBtn.onclick = () => {
      const targetId = eyeBtn.getAttribute("data-target");
      const input = parentElement.querySelector("#" + targetId);
      if (!input) return;
      input.type = input.type === "password" ? "text" : "password";
    };
  });

  // Social OAuth buttons (Google / Facebook / Discord)
  const openModal = (title, html) => {
    if (modalTitle) modalTitle.textContent = title;
    if (modalBody) modalBody.innerHTML = html;
    if (legalModal) legalModal.hidden = false;
  };
  const closeModal = () => { if (legalModal) legalModal.hidden = true; };

  parentElement.querySelectorAll(".btn-social").forEach((btn) => {
    btn.onclick = () => {
      const provider = btn.getAttribute("data-provider") || "google";
      const authUrl = oauthUrls[provider];
      if (authUrl) {
        try {
          window.top.location.href = authUrl;
        } catch (_e) {
          window.location.href = authUrl;
        }
        return;
      }
      const g = OAUTH_GUIDE[provider] || OAUTH_GUIDE.google;
      openModal(
        `OAuth 2.0 · ${g.label}`,
        `
          <p>OAuth 2.0 (${g.label}) · Redirect URI: <code>http://localhost:8501</code>.</p>
          <p><i>${g.console}</i></p>
          <pre>${g.section}</pre>
        `
      );
    };
  });

  // Legal modal links
  parentElement.querySelectorAll(".legal-link").forEach((linkBtn) => {
    linkBtn.onclick = () => {
      const key = linkBtn.getAttribute("data-modal") || "terms";
      const cfg = LEGAL_CONTENT[key] || LEGAL_CONTENT.terms;
      openModal(cfg.title, cfg.html);
    };
  });
  const modalClose = parentElement.querySelector("#modalClose");
  const modalOk = parentElement.querySelector("#modalOk");
  if (modalClose) modalClose.onclick = closeModal;
  if (modalOk) modalOk.onclick = closeModal;
  if (legalModal) {
    legalModal.onclick = (e) => {
      if (e.target === legalModal) closeModal();
    };
  }

  // Form submissions -> CCv2 trigger back to Python
  loginForm.onsubmit = (e) => {
    e.preventDefault();
    const dict = AUTH_I18N[activeLang];
    const username = (parentElement.querySelector("#loginUsername")?.value || "").trim();
    const password = parentElement.querySelector("#loginPassword")?.value || "";
    if (!username || !password) {
      loginAlert.textContent = dict.errMissingCred;
      loginAlert.hidden = false;
      return;
    }
    loginAlert.hidden = true;
    if (btnLogin) { btnLogin.disabled = true; btnLogin.textContent = dict.btnLoginWait; }
    setTriggerValue("action", {
      type: "login",
      username,
      password,
      nonce: Date.now(),
    });
  };

  registerForm.onsubmit = (e) => {
    e.preventDefault();
    const dict = AUTH_I18N[activeLang];
    const full_name = (parentElement.querySelector("#regFullName")?.value || "").trim();
    const email = (parentElement.querySelector("#regEmail")?.value || "").trim();
    const password = parentElement.querySelector("#regPassword")?.value || "";
    if (full_name.length < 2) {
      regAlert.textContent = dict.errNameShort;
      regAlert.hidden = false;
      return;
    }
    if (!/^[^@\\s]+@[^@\\s]+\\.[^@\\s]+$/.test(email)) {
      regAlert.textContent = dict.errEmailBad;
      regAlert.hidden = false;
      return;
    }
    if (password.length < 8) {
      regAlert.textContent = dict.errPwShort;
      regAlert.hidden = false;
      return;
    }
    regAlert.hidden = true;
    if (btnRegister) { btnRegister.disabled = true; btnRegister.textContent = dict.btnRegWait; }
    setTriggerValue("action", {
      type: "register",
      full_name,
      email,
      password,
      nonce: Date.now(),
    });
  };

  return () => {
    if (state && state.animId) {
      cancelAnimationFrame(state.animId);
      state.animId = null;
    }
  };
}
"""

_LIQUID_AUTH_COMPONENT = st.components.v2.component(
    "hose_liquid_auth",
    html=_AUTH_HTML,
    css=_AUTH_CSS,
    js=_AUTH_JS,
    isolate_styles=True,
)


def render_liquid_auth(
    *,
    mode: str = "login",
    error: str = "",
    notice: str = "",
    language: str = "vi",
    oauth_urls: dict[str, str] | None = None,
    key: str = "hose_auth_screen",
    on_action_change: Callable[[], None] | None = None,
) -> Any:
    """Mount the Christmas × Sunset-Coral Liquid Wave Login & Register CCv2 component."""
    cb = on_action_change if on_action_change is not None else (lambda: None)
    return _LIQUID_AUTH_COMPONENT(
        data={
            "mode": mode,
            "error": error,
            "notice": notice,
            "language": "en" if str(language).lower() == "en" else "vi",
            "oauth_urls": oauth_urls or {},
        },
        key=key,
        on_action_change=cb,
    )
