# Generative AI course website

A static website: no server or database needed. It works on GitHub Pages, a university web server or any static host.

## Folder contents

- `index.html`: the whole site (lectures, slide viewer, labs, slide search)
- `data/course.json`: lecture list, slide titles and slide text that the site reads
- `data/slides.json`: one record per slide (lecture, slide, title, text), plus one record per page of the extra readings for Lectures 2 and 6. This is the knowledge base for a future slide-reading chatbot (RAG).
- `downloads/extra/`: extra reading (Lecture 2: Discrete VAEs and the Gumbel-Softmax trick; Lecture 6: Towards reasoning models)
- `slides/l1 … l6/`: slide images used by the viewer
- `downloads/slides/`: lecture PDFs
- `downloads/labs/`: lab notebooks and handouts (PDF), plus the lecture notebooks for Lecture 2 (VAE), Lecture 3 (GAN on MNIST) Lecture 4 (English→French with MarianMT, with its architecture diagram) Lecture 5 (decoder-only next-token prediction) and Lecture 6 (prompting and reasoning; search and structured reasoning)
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

## Add Lecture 7 or 8 later

Send the new deck to Claude, or follow the same pattern: add slide images to `slides/l7/`, add the PDF to `downloads/slides/`, and add an entry to `data/course.json` (remove `"soon": true`).
