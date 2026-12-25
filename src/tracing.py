# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# tracing: one request = one trace, we see how long web, api, every model and database work
# it is off if OTEL_EXPORTER_OTLP_ENDPOINT is not set (our laptop, tests)

import os

from opentelemetry import trace

tracer = trace.get_tracer("odometer")


def start_tracing(name):
    if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return False
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    return True


def trace_api(app, engine):
    if start_tracing("api"):
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
        FastAPIInstrumentor.instrument_app(app, excluded_urls="health,ready,metrics", exclude_spans=["send", "receive"])
        SQLAlchemyInstrumentor().instrument(engine=engine)


def trace_web():
    if start_tracing("web"):
        from opentelemetry.instrumentation.requests import RequestsInstrumentor
        RequestsInstrumentor().instrument()
