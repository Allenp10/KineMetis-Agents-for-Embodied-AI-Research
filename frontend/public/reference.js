SwaggerUIBundle({
  dom_id: "#reference",
  url: "/openapi.json",
  validatorUrl: null,
  queryConfigEnabled: false,
  requestInterceptor(request) {
    if (new URL(request.url, location.href).origin !== location.origin) {
      throw new Error("Use the local controller only");
    }
    request.headers["X-Control"] = "1";
    return request;
  },
});
