export const config = {
  maxDuration: 60,
};

export default async function handler(request, response) {
  const apiUrl = process.env.DUCKMINI_API_URL;
  const apiToken = process.env.DUCKMINI_API_TOKEN;
  if (!apiUrl || !apiToken) {
    response.status(503).json({ detail: "Duckmini API proxy is not configured." });
    return;
  }
  if (request.method !== "GET" && request.method !== "POST") {
    response.setHeader("Allow", "GET, POST");
    response.status(405).json({ detail: "Method not allowed." });
    return;
  }

  let pathParts = Array.isArray(request.query.path)
    ? request.query.path
    : [request.query.path].filter(Boolean);
  if (pathParts.length === 0) {
    const requestUrl = new URL(request.url, `https://${request.headers.host || "localhost"}`);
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

  const upstreamUrl = `${apiUrl.replace(/\/$/, "")}/api/${route}`;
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
    });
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
    response.status(502).json({ detail: "Duckmini API is unavailable." });
  }
}
