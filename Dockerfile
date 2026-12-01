FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
COPY help_centre ./help_centre
RUN pip install --no-cache-dir -e .
ENV ROR_ROOT=/app
EXPOSE 8820
CMD ["ror", "serve"]
