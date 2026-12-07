# Generative AI course website

A static website: no server or database needed. It works on GitHub Pages, a university web server or any static host.

## Folder contents

- `index.html`: the whole site (lectures, slide viewer, labs, slide search)
- `data/course.json`: lecture list, slide titles and slide text that the site reads
- `data/slides.json`: one record per slide (lecture, slide, title, text, and the lecturer's speaker notes where a slide has them), plus one record per page of the extra readings for Lectures 2 and 6. This is the knowledge base for a future slide-reading chatbot (RAG).
- `downloads/extra/`: extra reading (Lecture 2: Discrete VAEs and the Gumbel-Softmax trick; Lecture 6: Towards reasoning models)
- `slides/l1 … l8/`: slide images used by the viewer
- `downloads/slides/`: lecture PDFs
- `downloads/labs/`: lab notebooks and handouts (PDF), plus the lecture notebooks for Lecture 2 (VAE), Lecture 3 (GAN on MNIST) Lecture 4 (English→French with MarianMT, with its architecture diagram) Lecture 5 (decoder-only next-token prediction) and Lecture 6 (prompting and reasoning; search and structured reasoning) and Lecture 7 (DDPM from scratch)
- `labdata/lab1/`: data files for Lab 1
- `labdata/lab2/`: saved SeqGAN weights for Lab 2 (two zips of about 85 MB each, so learners can skip training)

## Publish on GitHub Pages (free, public)

1. Create a public repository on GitHub, e.g. `genai-course`.
2. Upload everything in this folder to the repository's root. The total is about 240 MB. Use GitHub Desktop or `git push`, because the web uploader limits each file to 25 MB. GitHub accepts files up to 100 MB; the two Lab 2 weight files are about 85 MB each, so GitHub shows a size warning, which you can ignore.
3. In the repository, go to Settings → Pages. Under "Source", choose "Deploy from a branch" and select `main` / `(root)`.
4. After a minute, the site is live at `https://<your-username>.github.io/genai-course/`.

## Turn on the "Open in Colab" buttons

At the top of the script in `index.html`, set:

    const GITHUB = "<your-username>/genai-course/main";

Each notebook then gets an "Open in Colab" button that loads it straight from the repository.

## Test the site on your own computer

The site loads its data with `fetch`, so opening `index.html` by double-clicking won't work. In this folder, run:

    python -m http.server

Then open http://localhost:8000.

## Add or update a lecture

Send the new deck to Claude, or follow the same pattern: add slide images to `slides/lN/`, the PDF to `downloads/slides/`, an entry to `data/course.json`, and one record per slide to `data/slides.json`.

## Slide tutor ("Ask the tutor")

`tutor.js` adds a tutor panel to every page and an **Explain this slide** button under the slide viewer.

- Students use their **own free API key**: Google Gemini (free tier, key from https://aistudio.google.com/app/apikey) or OpenRouter (free models, key from https://openrouter.ai/keys). The key goes straight from the student's browser to the provider; this site never receives it. It is stored on their device only if they tick "Remember".
- Answers are grounded in `data/slides.json` (slide text, the lecturer's speaker notes and the extra readings): the tutor finds the relevant slides, always includes the slide being viewed (with its image for Gemini), and cites slides like "L4 · slide 25", which link back to the slide.
- Students choose the language (English, Türkçe, Svenska) and the level (Very simple, Step by step, Close to the slide).
- The rules the model follows are in the `systemPrompt()` function in `tutor.js`. Edit them there to change how the tutor behaves.
