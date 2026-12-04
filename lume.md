---
layout: product_landing
title: Lume
description: "Cinema, audio, radio, and live TV in one Mac player. Try Lume free for 7 days, then $19 one-time for up to 5 Macs. No subscription."
keywords: "Lume, macOS video player, VLCKit, yt-dlp, cinema player, A-B loop, live captions, network stream"
permalink: /lume/
product_theme: lume
product_css: /assets/css/lume.css
product_icon: /assets/images/lume/favicon-32.png
image: /assets/images/lume/screenshot.png
---

{% assign lume = site.data.lume %}
{% assign dl = lume.download_url %}

{% include lume-header.html %}

<main>
  <section class="lume-hero lume-wrap">
    <div class="lume-hero-copy">
      <h1>Lume</h1>
      <p class="lume-hero-kicker">Your films. Your music. Your player.</p>
      <p class="lume-hero-lede">
        A native Mac home for films, music, internet radio, and live TV. Open a folder, drop a file, or paste a stream URL. Settle in with cinema controls or an iPod-inspired audio player.
      </p>
      <div class="lume-cta-row">
        <a class="lume-btn lume-btn-primary" href="{{ dl }}">Try free for {{ lume.trial_days }} days</a>
        <a class="lume-btn lume-btn-ghost" href="{{ lume.checkout_url }}">Buy Lume · {{ lume.price }}</a>
      </div>
      <p class="lume-meta">Apple Silicon · macOS 14+ · {{ lume.price }} one-time · up to {{ lume.activation_limit }} Macs</p>
    </div>
    <div class="lume-hero-visual">
      <img
        class="lume-shot"
        src="/assets/images/lume/screenshot.png"
        width="1280"
        height="800"
        alt="Lume playing a local MP4 with transport controls">
    </div>
  </section>

  <section class="lume-features lume-wrap" id="features">
    <p class="lume-features-label">Features</p>
    <ul class="lume-feature-grid">
      <li class="lume-feature">
        <h3>Local + queue</h3>
        <p>Multi-select open, drag-and-drop, playlist advance, and continue watching on launch.</p>
      </li>
      <li class="lume-feature">
        <h3>Network URL</h3>
        <p>Paste HTTP streams or site pages. yt-dlp resolves YouTube and friends when available.</p>
      </li>
      <li class="lume-feature">
        <h3>VLCKit codecs</h3>
        <p>The formats you already expect from VLC, in a native SwiftUI shell.</p>
      </li>
      <li class="lume-feature">
        <h3>Scrub preview</h3>
        <p>Seek with thumbnail previews for local files via ffmpeg helpers.</p>
      </li>
      <li class="lume-feature">
        <h3>Captions</h3>
        <p>Sidecar SRT/VTT, embedded tracks, delay nudge, and optional live ASR.</p>
      </li>
      <li class="lume-feature">
        <h3>A-B loops</h3>
        <p>Mark loops per video, save them beside the file, jump back from the drawer.</p>
      </li>
      <li class="lume-feature">
        <h3>Cinema chrome</h3>
        <p>Autohide controls, translucent drawer, picture adjust, aspect and rotate.</p>
      </li>
      <li class="lume-feature">
        <h3>PiP + pin</h3>
        <p>Floating picture-in-picture sizes, always-on-top, fullscreen, keyboard map.</p>
      </li>
      <li class="lume-feature">
        <h3>Audio with character</h3>
        <p>An iPod-inspired player for your music library, audiobooks, bookmarks, and sleep timer.</p>
      </li>
      <li class="lume-feature">
        <h3>Internet radio</h3>
        <p>Browse stations by region, search for a favourite, or add your own stream URL.</p>
      </li>
      <li class="lume-feature">
        <h3>Live television</h3>
        <p>Browse channels and programme listings, then switch from the guide to a focused Watch view. Guide coverage varies by channel.</p>
      </li>
      <li class="lume-feature">
        <h3>One-time license</h3>
        <p>Full trial for {{ lume.trial_days }} days. Then {{ lume.price }} for up to {{ lume.activation_limit }} Macs. No subscription.</p>
      </li>
    </ul>
  </section>
  <section class="lume-pricing lume-wrap" id="pricing" aria-labelledby="lume-pricing-title">
    <div>
      <p class="lume-features-label">Make it yours</p>
      <h2 id="lume-pricing-title">One purchase. Up to {{ lume.activation_limit }} Macs.</h2>
      <p class="lume-price">{{ lume.price }} <span>one-time</span></p>
      <p class="lume-pricing-copy">Try every feature for {{ lume.trial_days }} days from first launch. Buy a personal license when you’re ready to keep playing. No subscription.</p>
      <div class="lume-cta-row">
        <a class="lume-btn lume-btn-primary" href="{{ lume.checkout_url }}">Buy Lume · {{ lume.price }}</a>
        <a class="lume-btn lume-btn-ghost" href="{{ dl }}">Download free trial</a>
      </div>
      <p class="lume-meta">Secure checkout through Polar. Any applicable taxes are shown at checkout.</p>
    </div>
    <div class="lume-activation">
      <h3>From checkout to playback</h3>
      <ol>
        <li>Buy Lume through Polar.</li>
        <li>Copy your license key from Polar’s customer portal.</li>
        <li>Open Lume’s License window, paste your key, and choose Activate.</li>
      </ol>
      <p>Moving to another Mac? Deactivate the old Mac in Lume to free an activation. <a href="/lume/support/">Get help with your license</a>.</p>
    </div>
  </section>
</main>

{% include lume-footer.html %}
