"use strict";

const Pronunciation = (() => {
  let active = null;
  let playback = null;
  const synth = window.speechSynthesis;
  synth?.getVoices();

  function status(text = "") {
    const message = document.getElementById("sound-status");
    message.textContent = text;
    message.hidden = !text;
  }

  function credit(clip) {
    const link = document.getElementById("sound-credit");
    link.hidden = !clip;
    if (clip) {
      link.href = clip.source;
      link.textContent = ["Викисклад", clip.author, clip.license].filter(Boolean).join(" · ");
    } else {
      link.removeAttribute("href");
      link.textContent = "";
    }
  }

  function stop(clearCredit = true) {
    if (active) active.setAttribute("aria-pressed", "false");
    active = null;
    const previous = playback;
    playback = null;
    previous?.controller?.abort();
    if (previous?.audio) previous.audio.pause();
    if (previous?.utterance) synth.cancel();
    status();
    if (clearCredit) credit(null);
  }

  function finish(item, error) {
    if (playback !== item) return;
    stop(false);
    if (error) status(error);
  }

  function speakLocally(text, item, unavailable = "Для этой карточки нужен немецкий голос на устройстве. Можно установить его в настройках озвучивания.") {
    const voices = synth?.getVoices().filter(voice => voice.localService && /^de(?:[-_]|$)/i.test(voice.lang)) || [];
    const voice = voices.find(voice => /^de[-_]de$/i.test(voice.lang)) || voices[0];
    if (!voice || typeof SpeechSynthesisUtterance === "undefined") {
      finish(item, unavailable);
      return;
    }
    const utterance = new SpeechSynthesisUtterance(text);
    item.utterance = utterance;
    utterance.voice = voice;
    utterance.lang = voice.lang.replaceAll("_", "-");
    utterance.rate = .9;
    utterance.onend = () => finish(item);
    utterance.onerror = () => finish(item, "Не удалось воспроизвести немецкий голос устройства.");
    synth.speak(utterance);
  }

  function playAudio(url, text, item, source = null) {
    const audio = new Audio(url);
    item.audio = audio;
    if (source) credit(source);
    audio.onended = () => finish(item);
    audio.play().catch(error => {
      if (playback !== item) return;
      if (source && error.name === "NotAllowedError") {
        finish(item, "Запись найдена. Нажми «Озвучить слово» ещё раз.");
        return;
      }
      credit(null);
      speakLocally(text, item);
    });
  }

  async function findAndPlay(text, item) {
    status("Ищу запись в Викисловаре…");
    const controller = new AbortController();
    item.controller = controller;
    const timeout = setTimeout(() => controller.abort(), 6000);
    let clip;
    let offline = false;
    try {
      clip = await DictionaryAudio.find(text, controller.signal);
    } catch {
      offline = true;
    } finally {
      clearTimeout(timeout);
    }
    if (playback !== item) return;
    status();
    if (clip) {
      playAudio(clip.src, text, item, clip);
    } else {
      const reason = offline ? "Викисловарь сейчас недоступен." : "В Викисловаре нет подходящей записи.";
      speakLocally(text, item, reason + " Для озвучивания можно установить немецкий голос на устройстве.");
    }
  }

  function hasRecording(card, part) {
    const source = STARTER_CARDS.find(item => item.id === card.id);
    const field = part === "example" ? "example" : "de";
    return Boolean(source && card[field] && card[field] === source[field]);
  }

  function play(card, part, button) {
    const text = part === "example" ? card.example : card.de;
    if (!text) return;
    const toggleOff = button === active;
    stop();
    if (toggleOff) return;
    active = button;
    active.setAttribute("aria-pressed", "true");
    const item = {};
    playback = item;

    if (hasRecording(card, part)) {
      playAudio("audio/" + card.id + "-" + part + ".wav", text, item);
    } else if (part === "word") {
      findAndPlay(text, item);
    } else {
      speakLocally(text, item);
    }
  }

  return {play, stop, hasRecording};
})();
