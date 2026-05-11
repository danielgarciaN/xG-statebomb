# Data

Guarda aquí los datos locales de StatsBomb Open Data.

Estructura esperada por la notebook:

```text
data/
  events/
    <match_id>.json
```

La notebook busca archivos con el patrón `data/events/*.json`. Si no encuentra eventos locales, usa un fallback sintético reproducible para que todo el pipeline pueda ejecutarse.
