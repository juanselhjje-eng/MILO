# MILO

Asistente personal local inspirado en JARVIS. Fase 1: cerebro Gemini, memoria SQLite,
carga de skills externas y consola interactiva.

## Requisitos

- Python 3.10+
- Una API key de Google AI Studio para Gemini.
- No se requiere infraestructura de pago ni servicios adicionales.

## Instalación

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Añade tu `GEMINI_API_KEY` en `.env`. No publiques ese archivo.

## Ejecutar

```bash
python main.py
```

Comandos disponibles: `/help`, `/skills`, `/memory`, `/refresh`, `salir`.

## Skills compatibles

Configura `SKILLS_DIR` para apuntar a la carpeta externa de skills.
MILO descubre recursivamente archivos `.md`, `.txt`, `.json` y `.py`.
Markdown, TXT y JSON pasan a formar parte del contexto de instrucciones.
Los scripts Python no se ejecutan automáticamente: para publicarlos como herramientas
se necesita un manifiesto vecino `nombre.tool.json` con `name`, `description`
y un esquema JSON `parameters`.

Ejemplo de manifiesto:

```json
{
  "name": "mi_herramienta",
  "description": "Describe qué hace la herramienta",
  "parameters": {
    "type": "object",
    "properties": {"consulta": {"type": "string"}},
    "required": ["consulta"]
  }
}
```

El cargador expone estas declaraciones a Gemini Function Calling y ofrece ejecución
explícita del script con argumentos JSON por stdin, tiempo límite y sin shell.
Los scripts externos son código no confiable: revísalos antes de habilitarlos.
La ejecución no está conectada automáticamente al ciclo conversacional.

## Memoria

SQLite guarda conversaciones y recuerdos estructurados en `MILO_DB_PATH`
(por defecto `data/milo.sqlite3`, excluido de Git). Los recuerdos se clasifican
como proyectos, preferencias o hechos y se actualizan por clave.

## Identidad visual

- Fondo: `#050505`
- Morado neón: `#A020F0`
- Violeta luminoso: `#D05BFF`
- Blanco: `#FFFFFF`

Las constantes están en `ui/theme.py`.

## Estructura

```
core/       cerebro, memoria y cargador de skills
modules/    futuras extensiones: PC, visión y WhatsApp
ui/         identidad visual y futura interfaz
assets/     recursos gráficos; coloca aquí logo.png
skills/     carpeta local para skills
main.py     consola interactiva
```

El único motor de IA integrado es Gemini mediante el SDK oficial `google-genai`.
La disponibilidad y límites del nivel gratuito dependen de la cuenta, la región y
el modelo vigente de Google.
