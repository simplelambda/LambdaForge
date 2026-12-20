# Informe técnico e integración de Knowledge y Agent Memory

Base revisada `f8aeff03c5a102447caa6ff60b4feae201ed353b`. El lanzamiento del
repositorio sigue en 0.19.0. El candidato local se identifica como `0.19.0+memory.1`.
Véanse la [guía en inglés](KNOWLEDGE_INTEGRATION.md), el
[ejemplo ejecutable](../../examples/knowledge_memory.py) y el
[registro de aceptación](IMPLEMENTATION.es.md).

## Diagnóstico y decisiones

El punto de partida ya conservaba dos espacios Markdown, revisiones por hash,
aprobaciones locales y referencias a evidencia. La lista de acciones del agente
rechazaba propuestas de memoria que el servicio admitía. Algunas operaciones solo
consultaban Knowledge. Al paginar, la cantidad de candidatos léxicos cambiaba con
la página. El codificador bilingüe cubría un vocabulario fijo y el estado del índice
no bastaba para detectar cambios de modelo. La exportación documental omitía el
historial. Una interrupción tras retirar datos podía dejar el diario atrasado.

| Responsabilidad | Implementación en LambdaForge |
| --- | --- |
| Documentos y procedencia | `agents/knowledge.py` y `knowledge_archive.py` validan Markdown, identidad, revisiones, referencias y diario |
| Recuperación | `embeddings.py`, `semantic.py`, `retrieval.py` y `context.py` separan proveedor, fragmentación, ranking y selección |
| Permisos | `approvals.py`, `services.py`, `contracts.py`, `errors.py`, `catalog.py`, `response_models.py` y `mcp_server.py` comparten acciones y respuestas |
| Portabilidad | `knowledge_backup.py` valida inventario, proyecto y huellas antes de restaurar |
| Archivo y retirada | `api/client.py`, `api/retirement.py`, `JobService` y `JobArchiveService` vinculan los planes y registran el avance |
| Distribución | `pyproject.toml`, `tools/build_memory_wheel.py`, recursos de agente y flujo CI |

El agente accede solo al proyecto y a los espacios concedidos. Cada espacio tiene
su propio índice. Los identificadores de agente, conversación y turno son procedencia.
Studio conserva su historial de conversación, sesiones, ejecuciones de agentes y
selección temporal. No hay promoción automática a un repositorio global o del workspace.
Una nota es una interpretación. El estado operativo y la etiqueta epistémica se evalúan
por separado. Ni una similitud alta ni la etiqueta `validated` verifican una hipótesis.

## Integración paso a paso

### Identidad e inicialización

Consulta `AgentServices(root).project_info().data["project_id"]` antes de trasladar
un proyecto existente. Conserva ese ID en `[tool.lambdaforge]` del pyproject.toml
más cercano. En un proyecto nuevo puedes declarar `project_id = "lab-42"`.
No reasignes el ID a otro proyecto. Crea una sesión nueva al cambiar de proyecto.
Ejecuta `python examples/knowledge_memory.py` para probar el flujo en un directorio
temporal. Para un proyecto real, inicializa cada espacio solo por decisión del operador.

```python
from pathlib import Path
from lambdaforge.agents import AgentServices, KnowledgeService, ProjectScope

root = Path.cwd()
scope = ProjectScope(root)
personal = KnowledgeService(scope)
memory = KnowledgeService(scope, space="memory")
personal.initialize()
memory.initialize()
session = AgentServices(root, permissions=("READ", "PLAN", "WRITE_PROJECT"),
                        spaces=("memory", "knowledge"), writable_spaces=("memory",))
print(session.knowledge_spaces().data)
print(session.agent_actions().data)
```

El acceso por defecto permite READ y PLAN. Para un agente sin acceso al cuaderno
personal usa `spaces=("memory",)`. Para prohibir propuestas usa `writable_spaces=()`.
Solo el proceso local de confianza debe recibir objetos `KnowledgeService`,
`ApprovalService` o `KnowledgeBackup`. La interfaz para entradas del modelo es
`AgentServices` o MCP. Un proceso con acceso irrestricto a la cuenta del sistema
operativo queda fuera de este aislamiento.

### Referencias, historial y consolidación

```python
note = personal.create("finding", "Partición de validación",
    body="Se detectaron registros repetidos.",
    evidence_refs=[{"kind": "job", "id": "job-example"}], epistemic="observed")
memo = memory.create("decision", "Particiones", body="Revisar la separación por paciente.")
key = memo["metadata"]["id"]
changed = memory.relate(key, revision=memo["revision"], target_space="knowledge",
    target_id=note["metadata"]["id"], target_revision=note["revision"],
    relation="supported_by", reason="Fijar la observación original")
history = memory.history(key)
original = memory.revision(key, memo["revision"])
links = personal.relations(note["metadata"]["id"], "memory", incoming=True)
checks = session.knowledge_verify_references(note["metadata"]["id"], space="knowledge")
```

El Job del ejemplo es ficticio. Para una revisión de estudio usa
`{"kind":"revision","series_id":series_id,"id":revision_hash}`. Para un producto
o dataset conserva el ID completo de contenido. Mantén las referencias aunque ya
no se puedan resolver. El verificador consulta metadatos locales y distingue la
disponibilidad de la comprobación de bytes. Un registro importado puede carecer del
diario necesario. No todas las clases de referencia tienen un verificador nativo.

Consulta `knowledge_review` para detectar títulos iguales, vecinos y vínculos explícitos
de contradicción o sustitución. La similitud no puede decidir si dos condiciones
experimentales son equivalentes. Para fusionar, propone `memory.update` con el texto
consolidado y una lista `relations` de objetos con `space`, `id`, `revision` y
`relation="derived_from"`. Revisa y aprueba por separado cada `memory.archive`.
También se admiten `supported_by`, `contradicts`, `supersedes`, `related` y `verified_by`.
Una relación no cambia por sí sola el estado del destino. No hay fusión destructiva
automática ni detector general de contradicciones en lenguaje natural.

### Recuperación y contexto

```python
page = session.knowledge_search("paciente", space="memory", mode="hybrid",
    policy="operational", limit=10, auto_index=False)
context = session.knowledge_context("paciente", agent="reviewer", goal="validación",
    spaces=["memory", "knowledge"], selected=[{"space":"memory", "id":key,
    "revision":changed["revision"]}], budget=2500, limit=6, auto_index=False)
if context.status == "ok":
    print(context.data["methods"], context.data["used"])
else:
    print(context.error.code)
```

En la sesión, la política operativa limita la memoria automática a registros activos.
Knowledge admite borradores, propuestas y cuestiones abiertas. Se excluyen refutaciones.
`general` incluye todos los estados y es el valor inicial de `KnowledgeService.search`.
`historical` consulta registros archivados, sustituidos, obsoletos o invalidados.
Usa `knowledge_audit` para el diario. Las selecciones explícitas pueden incluir una
revisión archivada. Studio debe conservar quién la seleccionó. El indicador `selected`
por sí solo no acredita una decisión humana. La diversidad se calcula por solapamiento
de palabras. `agent` identifica la petición y no concede privilegios.

Muestra espacio, ID, revisión, procedencia, estado y componentes del ranking.
El presupuesto cuenta caracteres de los extractos. Aplica además el límite de tokens
del proveedor. Trata el texto como datos no confiables y desactiva contenido activo.
No registres cuerpos, credenciales ni transcripciones en trazas.

La búsqueda literal usa FTS5. La híbrida combina rangos léxicos, etiquetas exactas y
coseno mediante Reciprocal Rank Fusion con constante 60. Se filtra antes de ordenar
y se desempata por ID. Sigue `next_offset` hasta que sea nulo. Reinicia la consulta
si cambia el índice. No existe un snapshot compartido entre páginas. `similarity` es
el coseno y `score` es la puntuación del ranking. `min_similarity` solo filtra vectores.

### Proveedores e indexación

El núcleo funciona sin Obsidian, Torch ni modelo neuronal. El extra `agents` habilita
el SDK oficial de MCP. El extra `embeddings` añade `sentence-transformers>=5,<8`.
Instala el extra únicamente en el entorno elegido por el operador. Con la rueda local
puedes usar `python -m pip install 'dist/memory/lambdaforge-0.19.0+memory.1-py3-none-any.whl[embeddings]'`.
Provisiona y comprueba los pesos por separado. El proveedor local trabaja en CPU,
sin descargar durante la búsqueda ni habilitar código remoto.

```python
from lambdaforge.agents import EmbeddingConfig, register_local_model

def preparar(memory, snapshot, revision, progreso):
    config = EmbeddingConfig("local", "Qwen3-Embedding-0.6B", revision, 1024, batch_size=8)
    register_local_model(config, Path(snapshot))
    memory.configure(config)
    return memory.index_embeddings(progress=progreso)
```

Vuelve a registrar la ruta de confianza al iniciar cada proceso. La revisión debe
identificar pesos inmutables. Para otro codificador local usa `register_encoder(config,
funcion_por_lotes)`. La configuración, los prefijos y las dimensiones participan en la
huella. `EmbeddingConfig()` activa los 20 conceptos bilingües y
`EmbeddingConfig(provider="disabled")` desactiva los vectores. La disponibilidad
observada de una instalación no garantiza que la primera inferencia tenga éxito.

Ejecuta la preparación en un hilo de Studio y envía el progreso a la interfaz.
`memory.index_status()` informa de modelo, disponibilidad, compatibilidad, cobertura,
pendientes y último estado observado. `auto_index=False` evita calcular vectores
pendientes en una consulta, aunque el modelo puede tener que cargarse para la pregunta.
Muestra `requested_mode`, `mode`, `warnings` y `error_code` si se vuelve a texto.
El índice se actualiza tras escrituras nativas. Los cambios externos se detectan en la
siguiente consulta después de cinco segundos o con `reindex()`. La búsqueda vectorial
recorre los fragmentos filtrados. El límite es 10 000 notas por espacio y 64 KiB por nota.

### Propuestas y herramientas MCP

```python
from lambdaforge.agents import ApprovalService
from lambdaforge.agents.mcp_server import create_server

server = create_server(root, toolsets=("core", "knowledge"), spaces=("memory",),
    writable_spaces=("memory",), permissions=("READ", "PLAN", "WRITE_PROJECT"))
args = dict(kind="task", title="Revisar fuga", body="Comprobar el reparto.",
            reason="Control de duplicados", source="conversation-demo/turn-2")
plan = session.preview_agent_action("memory.create", args)
request = session.request_agent_action("memory.create", args)
if request.status == "ok":
    ticket = request.data["request_id"]
    review = ApprovalService(scope).inspect(ticket, include_arguments=True)
```

La interfaz local muestra argumentos, efecto, alcance, ID, caducidad y hash exactos.
Solo al confirmar una persona el ID mostrado puede ejecutarse el manejador siguiente.
No lo registres como herramienta. Para rechazar usa `reject_local(ticket)`.

```python
def confirmar_en_studio(scope, ticket, hash_mostrado, id_tecleado):
    return ApprovalService(scope).approve_local(ticket, plan_hash=hash_mostrado,
        channel="studio", confirmation=id_tecleado)
```

Tras la aprobación llama una vez a `session.apply_agent_action(ticket, hash_mostrado)`.
Si se pierde la respuesta, consulta `agent_action_status`. El revisor puede usar
`ApprovalService(scope).reconcile(ticket)` si la revisión actual y el evento confirmado
corresponden a la operación. Si falta evidencia, inspecciona el caso sin repetirlo.
Los registros firmados caducan para aprobación o aplicación en un máximo de 900 segundos.
Una edición exige la revisión vigente. La creación local admite `request_id` estable
para reintentos idénticos.

| Operación | Herramientas, según permisos y `tools/list` |
| --- | --- |
| Descubrimiento | `project_info`, `agent_actions`, `knowledge_spaces`, `knowledge_status`, `knowledge_index_status`, `knowledge_templates`, `knowledge_obsidian_status` |
| Consultas | `knowledge_list`, `knowledge_search`, `knowledge_read`, `knowledge_history`, `knowledge_context`, `knowledge_audit` |
| Relaciones | `knowledge_relations`, `knowledge_backlinks`, `knowledge_related`, `knowledge_review`, `knowledge_verify_references` |
| Vistas | `knowledge_list_hypotheses`, `knowledge_list_decisions`, `knowledge_list_open_questions` |
| Índice y exportación | `knowledge_reindex`, `knowledge_export` para previsualizar |
| Propuestas | `knowledge_pending`, `preview_agent_action`, `request_agent_action`, `agent_action_status`, `apply_agent_action` |

Las acciones de notas son `memory.create/update/archive` y
`knowledge.create/update/archive/link/export`, cada una por su nombre completo.
No expongas purga, restauración masiva ni configuración como herramientas del agente.
Usa `status` y `error.code` de la fachada. Ante `OPERATION_CONFLICT` o `PLAN_STALE`
recarga y compara. `RECORD_ARCHIVED` exige consultar el historial. `NOT_FOUND` indica
una identidad ausente. `APPROVAL_EXPIRED` requiere otra solicitud. `PERMISSION_DENIED`
exige revisión del operador. `INDEX_STALE` permite actualizar derivados y
`PROVIDER_UNREACHABLE` permite continuar con texto. Las excepciones de los servicios
locales son distintas de la respuesta estructurada de la fachada.

### Migración, respaldo y retirada

Conserva una copia privada del proyecto cerrado y de las bases de Studio. V1 y V2
siguen legibles. V3 se escribe en la siguiente edición. Las modificaciones manuales
externas no generan retroactivamente revisiones ni atribución. Tras migrar puedes
ejecutar `memory.reindex(rebuild=True)`. El ZIP documental de `preview_export` y
`export` conserva las notas del espacio. El respaldo conjunto incluye las revisiones,
las relaciones, el diario, la configuración y los comprobantes inertes de propuestas.

```python
from lambdaforge.agents import KnowledgeBackup

backup = KnowledgeBackup(scope)
saved = backup.create("private.zip")
preview = backup.restore("private.zip", sha256=saved["sha256"])
```

Guarda el SHA-256 por un canal separado. En un destino limpio del mismo proyecto,
copia el ZIP al proyecto, revisa el plan y usa `apply=True`. Se aceptan archivos
idénticos para reanudar y se rechazan conflictos. El ZIP admite hasta 50 000 archivos
y 128 MiB de datos. No está cifrado. Excluye secretos de firma, permisos ejecutables,
pesos, índices, plugins, conversaciones y resultados. Conserva por separado el entorno
original si necesitas recuperar aprobaciones activas. La restauración no es una
transacción entre sistemas de archivos.

En `LambdaForgeAPI` usa `archive_job(job_id)` y, tras revisión,
`archive_job(job_id, dry_run=False, plan_hash=plan.plan_hash)`. Consulta
`archive_status(job_id)` antes de mostrar el traslado como terminado. Una copia
verificada puede seguir pendiente de liberación. Para retirada local usa
`retire_lineage(key)` y después `retire_lineage(key, plan_hash=plan["plan_hash"])`.
Se registra la intención antes de borrar, se reconcilian los comprobantes locales y
se vuelve a comprobar el alcance restante. Siguen vigentes las retenciones de series.
No se presupone atomicidad con un clúster remoto.

## Evaluación reproducible

Ejecuta `PYTHONPATH=src python tests/agents/benchmark_memory.py --extra-notes 10000`.
Para el modelo añade `--snapshot RUTA` a un directorio ya provisionado de Qwen.
Se usaron dos hilos de CPU, 20 consultas bilingües con un único documento objetivo
y cuatro consultas negativas. Hay casos sobre fuga entre particiones, modelos,
entrenamiento, diagnósticos y coincidencias técnicas engañosas.

| Método | Recall@3 | Precision@3 | MRR@3 | Negativas con resultados | Media en ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Texto | 0,25 | 0,083 | 0,25 | 0/4 | 1,96 |
| Conceptos | 0,50 | 0,167 | 0,50 | 2/4 | 2,33 |
| Híbrido conceptual | 0,60 | 0,200 | 0,60 | 2/4 | 2,67 |
| Qwen | 1,00 | 0,333 | 0,925 | 4/4 | 312,20 |
| Híbrido con Qwen | 1,00 | 0,333 | 0,925 | 4/4 | 307,21 |
| Híbrido con Qwen y umbral 0,5 | 0,95 | 0,317 | 0,875 | 3/4 | 293,83 |

Con un solo objetivo, Precision@3 tiene un máximo de 1/3. El índice textual inicial
tardó 0,033 s, los conceptos añadieron 0,011 s y el modelo con carga tardó 12,74 s.
El máximo RSS acumulado del proceso pasó de 26,9 a 3373,6 MiB. La medición de calidad
terminó antes de interrumpir la última prueba de volumen. En otra ejecución completa
el híbrido conceptual tardó 0,225/0,0055 s para 100 notas, 1,878/0,016 s para 1000
y 27,444/0,158 s para 10 000. Cada par compara la primera búsqueda tras ampliar el
corpus con la siguiente, sin incluir la creación de Markdown. No se midieron 10 000
notas neuronales. Las cifras dependen de la carga del equipo.

Se midió [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
con licencia Apache 2.0, dimensión 1024 y revisión
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. Como alternativa de menor dimensión,
[multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
usa 384 dimensiones, licencia MIT y prefijos de consulta y pasaje. No se midió E5
localmente. No se distribuyen pesos. La muestra sintética y las falsas coincidencias
aconsejan calibrar por proyecto antes de elegir modelo y umbral.

## Adopción por AIStudio

1. Ejecuta `python tools/build_memory_wheel.py` con las dependencias de desarrollo
   disponibles. Verifica el SHA-256 de la rueda en `dist/memory/`.
2. En la actualización del consumidor, conserva la versión previa para reversión.
   Incorpora la rueda en `backend/vendor` y actualiza la versión y huella de
   `backend/build.py`, el requisito de `backend/requirements.txt` y la constante de
   `backend/projects.py`. Revisa la comprobación de versión de `frontend/src/main.ts`.
3. Prueba primero en un proyecto desechable. Redescubre herramientas al cambiar de
   proveedor. Usa la fachada pública para consultas y el revisor local para autorización.
   Evita acceder a tablas SQLite, rutas internas, símbolos privados o texto de la CLI.
4. Verifica reapertura, recuperación del contexto, conflicto de edición, rechazo,
   restauración y reversión. No reutilices un lector antiguo con documentos V3 sin
   comprobar su compatibilidad. Consulta el registro de aceptación antes de desplegar.

## Evidencia de aceptación y límites

| Criterios | Pruebas y alcance |
| --- | --- |
| 1–4, 17–18 | `test_agent_memory.py` y `test_knowledge_scope.py` prueban creación, separación de espacios y operación sin Obsidian ni modelo neuronal |
| 5–7, 12–14 | `test_memory_retrieval.py` comprueba ranking paginado, enlaces fijados, permisos, filtros, proveedores, cambios externos e índice derivado. El benchmark mide el modelo local real |
| 8–11, 15 | `test_approvals.py`, `test_knowledge_archive.py` y `test_memory_retrieval.py` cubren conflicto, concurrencia, caducidad, revisiones, restauración interrumpida y reconciliación |
| 2, 16, 19–20 | `test_mcp_protocol.py` comprueba el SDK oficial entre sesiones, y `test_http_protocol.py` la integración de protocolo. Se ensayó la rueda en una copia del backend de Studio |

El [registro de aceptación](IMPLEMENTATION.es.md) recoge los recuentos por entorno.
La [CI del commit base](https://github.com/simplelambda/LambdaForge/actions/runs/50511519419)
falló por las importaciones de Torch y la comprobación de tipos. La corrección separa
colección ligera, interoperabilidad con Torch, pruebas MCP y empaquetado. Durante
las pruebas se corrigieron además simulaciones obsoletas de servicios e identidad,
tipos en filtros de datasets y entradas de Work, y la preservación de entornos
incompletos. No se modificaron las comprobaciones de identidad científica.

El ensayo del backend no cubre la interfaz gráfica ni las cuentas de proveedores.
La ejecución global se interrumpió al 23 %. Falta completarla y observar el resultado
del flujo remoto actualizado. No se ejecutaron operaciones en clústeres reales.
Como siguiente paso de integración, ensaya el reemplazo y la reversión de la rueda
en una copia de escritorio con datos ficticios antes de actualizar la distribución.
