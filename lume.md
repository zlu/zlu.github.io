---
layout: product_landing
title: Lume
description: "Cinema, audio, radio, and live TV in one Mac player. Try Lume free for 7 days, then $19 one-time for up to 5 Macs. No subscription."
keywords: "Lume, macOS video player, internet radio, live TV, programme guide, audio player, VLCKit, yt-dlp, A-B loop"
permalink: /lume/
product_theme: lume
product_css: /assets/css/lume.css
product_icon: /assets/images/lume/favicon-32.png
image: /assets/images/lume/tv-guide.png
---

{% assign lume = site.data.lume %}
{% assign dl = lume.download_url %}

{% include lume-header.html %}

<main>
  <section class="lume-hero lume-wrap">
    <div class="lume-hero-copy">
      <h1>Lume</h1>
      <p class="lume-hero-kicker">Cinema. Radio. TV. One Mac app.</p>
      <p class="lume-hero-lede">
        Tune into internet radio. Browse live TV with a programme guide. Settle in with a film or your music library. Four dedicated players, together in one native Mac app.
      </p>
      <div class="lume-cta-row">
        <a class="lume-btn lume-btn-primary" href="{{ dl }}">Try free for {{ lume.trial_days }} days</a>
        <a class="lume-btn lume-btn-ghost" href="{{ lume.checkout_url }}">Buy Lume · {{ lume.price }}</a>
      </div>
      <nav class="lume-mode-links" aria-label="Explore Lume players">
        <a href="#television">Explore live TV</a>
        <a href="#radio">Explore radio</a>
        <a href="#features">Cinema &amp; audio</a>
      </nav>
      <p class="lume-meta">Apple Silicon · macOS 14+ · {{ lume.price }} one-time · up to {{ lume.activation_limit }} Macs</p>
    </div>
    <div class="lume-hero-visual">
      <img
        class="lume-shot"
        src="/assets/images/lume/tv-guide.png"
        width="2240"
        height="1480"
        alt="Lume TV with channel groups, live preview, and a programme guide">
      <p class="lume-shot-caption">The TV guide in Lume. Example programme listings shown.</p>
    </div>
  </section>

  <section class="lume-showcase lume-wrap" aria-labelledby="lume-live-title">
    <div class="lume-showcase-intro">
      <p class="lume-features-label">Beyond the play button</p>
      <h2 id="lume-live-title">Something to listen to.<br>Something to look forward to.</h2>
      <p>Your stations and channels have a place of their own, with controls made for live listening and watching.</p>
    </div>
    <article class="lume-showcase-row" id="radio" aria-labelledby="lume-radio-title">
      <div class="lume-showcase-copy">
        <p class="lume-showcase-eyebrow">Internet radio</p>
        <h3 id="lume-radio-title">Find your next favourite station.</h3>
        <p>A dedicated receiver for a world of sound. Browse presets by region, search the station list, and tune in without digging through stream URLs.</p>
        <ul>
          <li>Regional presets and a searchable station browser.</li>
          <li>Your own stations, saved from stream URLs.</li>
          <li>Tuning status, retry, and listening controls in one view.</li>
        </ul>
      </div>
      <figure>
        <img class="lume-shot" src="/assets/images/lume/radio.png" width="1800" height="1360" loading="lazy"
             alt="Lume Radio receiver with region navigation, station search, station list, and playback controls">
        <figcaption class="lume-shot-caption">The radio receiver, shown with regional station presets.</figcaption>
      </figure>
    </article>
    <article class="lume-showcase-row lume-showcase-row-tv" id="television" aria-labelledby="lume-tv-title">
      <div class="lume-showcase-copy">
        <p class="lume-showcase-eyebrow">Live television</p>
        <h3 id="lume-tv-title">See what’s on. Settle into watching.</h3>
        <p>Browse a timeline of programmes beside a live preview. Choose a channel, check programme details, then switch to Watch mode for the bigger picture.</p>
        <ul>
          <li>Channel groups, search, and your own stream URLs.</li>
          <li>Programme timelines and details where guide data is available.</li>
          <li>Guide and Watch views, plus full-screen playback.</li>
        </ul>
      </div>
      <figure>
        <img class="lume-shot" src="/assets/images/lume/tv-guide.png" width="2240" height="1480" loading="lazy"
             alt="Lume TV guide showing a channel sidebar and programmes aligned on a shared timeline">
        <figcaption class="lume-shot-caption">The TV interface with example programme listings. Stream availability and guide coverage vary by channel.</figcaption>
      </figure>
    </article>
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
