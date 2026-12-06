export const config = {
  maxDuration: 15,
};

const UPSTREAM_TIMEOUT_MS = 8000;

export default async function handler(request, response) {
  const apiUrl = (process.env.DUCKMINI_API_URL || "").trim().replace(/\/+$/, "");
  const apiToken = (process.env.DUCKMINI_API_TOKEN || "").trim();
  if (!apiUrl || !apiToken) {
    response.status(503).json({ detail: "Duckmini API proxy is not configured." });
    return;
  }
  if (request.method !== "GET" && request.method !== "POST") {
    response.setHeader("Allow", "GET, POST");
    response.status(405).json({ detail: "Method not allowed." });
    return;
  }

  const requestUrl = new URL(request.url, `https://${request.headers.host || "localhost"}`);
  const requestedPath = request.query?.path;
  let pathParts = Array.isArray(requestedPath)
    ? requestedPath
    : [requestedPath].filter(Boolean);
  if (pathParts.length === 0) {
    if (requestUrl.pathname.startsWith("/api/")) {
      pathParts = requestUrl.pathname
        .slice("/api/".length)
        .split("/")
        .filter(Boolean)
        .map(decodeURIComponent);
    }
  }
  const route = pathParts.map(encodeURIComponent).join("/");
  if (!route) {
    response.status(404).json({ detail: "API endpoint not found." });
    return;
  }

  const upstreamUrl = new URL(`${apiUrl.replace(/\/$/, "")}/api/${route}`);
  requestUrl.searchParams.forEach((value, key) => {
    if (key !== "path") upstreamUrl.searchParams.append(key, value);
  });
  const headers = {
    Authorization: `Bearer ${apiToken}`,
    "Content-Type": request.headers["content-type"] || "application/json",
  };
  if (request.headers.origin) headers.Origin = request.headers.origin;
  if (request.headers["sec-fetch-site"]) {
    headers["Sec-Fetch-Site"] = request.headers["sec-fetch-site"];
  }

  try {
    const upstream = await fetch(upstreamUrl, {
      method: request.method,
      headers,
      body: request.method === "POST"
        ? JSON.stringify(request.body ?? {})
        : undefined,
      signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
    });
    if (!upstream.ok && upstream.status >= 500) {
      const timedOut = upstream.status === 504;
      response.status(timedOut ? 504 : 502).json({
        detail: timedOut
          ? "Render timed out while processing this request. Retry in a moment."
          : "Render could not complete this request. Check the backend service logs.",
      });
      return;
    }
    const contentType = upstream.headers.get("content-type") || "application/json";
    response.status(upstream.status);
    response.setHeader("Content-Type", contentType);
    response.setHeader("Cache-Control", "no-store");
    for (const headerName of ["x-simulation-active", "x-steps-remaining"]) {
      const value = upstream.headers.get(headerName);
      if (value) response.setHeader(headerName, value);
    }
    response.send(Buffer.from(await upstream.arrayBuffer()));
  } catch (error) {
    console.error("Duckmini API proxy request failed:", error);
    const timedOut = error?.name === "TimeoutError" || error?.name === "AbortError";
    response.status(timedOut ? 504 : 502).json({
      detail: timedOut
        ? "Duckmini backend did not respond within 8 seconds. Retry in a moment."
        : "Duckmini backend is unavailable. Check the Render service status.",
    });
  }
}
