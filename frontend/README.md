# AgentProofAI Ticket Console

`index.html`, `style.css`, and `script.js` are a static prototype with a ticket
form and browser-local history. The files in `src/` are empty placeholders;
there is no React or Vite application to build.

To preview the static UI, run this from the AgentProofAI project root:

```powershell
python -m http.server 5500 --bind 127.0.0.1 --directory frontend
```

Open `http://127.0.0.1:5500/`. The prototype does not send a JWT bearer token,
and the API does not enable CORS for the separately hosted page. Ticket
submission is not a working end-to-end browser flow as shipped. Use the
[Swagger workflow in the main README](../README.md#run-the-api-locally) to
register, log in, and classify a ticket against the current API.

On the same browser origin, the console reads saved settings and history from
the previous brand's storage keys until new values are saved under AgentProofAI.
