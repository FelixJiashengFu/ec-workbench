import { rhf } from "./rhf.mjs";
self.onmessage = ({ data }) => {
    try {
        const result = rhf(data, (percent) => self.postMessage({ percent }));
        self.postMessage({ result });
    } catch (error) {
        self.postMessage({ error: error.message, diagnostics: error.diagnostics || null });
    }
};
