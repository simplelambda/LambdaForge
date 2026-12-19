# Historial de cambios

Español · [English detallado](CHANGELOG.md)

Este historial español sigue Keep a Changelog y Semantic Versioning. Resume todas las versiones;
el fichero inglés enlazado conserva el inventario exhaustivo de cada corrección y cambio histórico.
El repositorio aún no tiene tags: 0.1.0 y 0.2.0 se reconstruyeron a partir de commits de versión y
metadata empaquetada.

## [Sin publicar]

### Añadido

- Archivado opcional de Jobs en un montaje o perfil de almacenamiento separado, con copia
  o movimiento verificados y acceso a resultados, artefactos, exportación y extensión de Studies fijos.

- Las extensiones de sweeps fijos admiten valores JSON estructurados y pueden
  reutilizar evidencia publicada por un retry exitoso aunque falte el resultado del Job original.
- La revisión Git de un proyecto anidado ignora cambios externos al proyecto. Las extensiones
  conservan y analizan por separado las cohortes de código de retries nativos aprobados.

- Las extensiones de Studies fijos exponen contratos Python tipados y HTTP autenticados,
  aprobaciones separadas de código y operación, y diagnósticos por campo. Un origen
  terminal parcial conserva sus Runs correctos sin relanzar las celdas incompletas.
  La colección portable se importa como una sola serie de lectura con Runs, Attempts,
  métricas, curvas y artefactos nativos.

- Reconciliación con vista previa de reservas GPU huérfanas. El borrado concilia las reservas
  verificadas antes de destruir su evidencia; el estado del Study identifica el bloqueo si el
  coordinador sigue activo sin Runs.

- Rondas JTT reanudables con validación y checkpoints nativos de época en PyTorch, con último
  estado reanudable y mejores pesos por separado. Diagnósticos por grupos ya asignados y árboles
  superlevel portables que responden consultas sin reajustar.

- CV agrupada con folds congelados del dataset, balanceo categórico/multietiqueta, planes internos
  y predicciones fuera de muestra verificadas por ID; métricas multietiqueta con máscara, BCE/MSE
  ponderadas y Just Train Twice con detección de errores solo en entrenamiento y elección
  entre reiniciar o continuar desde el mejor checkpoint.
- Medoides de clusters para vectores o distancias precalculadas, y acuerdo de vecindarios entre
  representaciones con soporte explícito ante empates.

- Works y Studies pueden consumir artefactos registrados de ejecuciones finalizadas con
  `result.artifacts`. En el mismo clúster se fija y reutiliza la evidencia sin copia y las vistas
  previas muestran ubicación y procedencia. La API abre archivos verificados de un Run exacto.
- La selección de productos de modelos admite ejecuciones importadas verificadas, sin aceptar
  directorios arbitrarios, enlaces simbólicos ni archivos sin registrar.

- Borrado por lotes desde Work y Studies en la consola: filtrar, revisar Jobs exactos y tamaño, y
  confirmar las entradas elegibles. Un bloqueo individual no detiene el resto del lote.
  Work, Studies y Datasets ofrecen una barra común, selección por rango y vista previa de Delete
  all según el filtro. En Datasets solo se borran copias exactas de la ubicación elegida.

- Herramientas Conda con resolución independiente, bootstrap/envío gestionados, reutilización
  verificada y acceso a archivos instalados con `self.tools.runtime(...).resource(...)`. Pueden
  ejecutar binarios sin instalar Python, LambdaForge ni el proyecto en el prefijo aislado.

- Captura SSH por contraseña hasta EOF real de ambas salidas, no flags temporales de buffer/salida;
  bytes concurrentes y acotados conservan salidas grandes/Unicode y notifican fallos parciales sin
  repetir comandos. Inventario Conda transmite solo campos de identidad validados y distingue
  metadata malformada, fallo de protocolo y discrepancia real, sin invalidar prefijos existentes.

- Recuperación nativa de Studies con concurrencia revisada (`execution.max_parallel` y
  `runs_per_gpu`), huellas históricas, estado fijo/adaptativo y límites heredados. Aprobación
  operativa separada, preview exacto, dispatcher/telemetría y auditoría conservan Execution/Run,
  evidencia exitosa y presupuesto gastado; cambios científicos/presupuestarios siguen rechazados.

- Verificación interrumpida conserva fase/comando/estado/stdout/stderr redactados y distingue
  terminación SSH desconocida de fallos de paquetes. Reconecta sesiones muertas solo para nuevas
  operaciones, sin repetir comandos inciertos. Works CPU no verifican GPU solo por usar wheels CUDA.
  Reparación nativa retira reservas de publicación con propietario muerto acreditado y
  `lf clean --environment ID` limita la limpieza/reconstrucción a prefijos exactos, respetando
  referencias y sin sellar instalaciones incompletas ni alterar dependencias/evidencia.
- El registro de cola admite estados anteriores vacíos/truncados si la solicitud nativa acredita
  propiedad exacta: conserva al predecesor desconocido bloqueando, sin error JSON ni falso término.
  Lecturas acotadas de archivos regulares y diagnósticos con rutas mantienen destino/FIFO/
  liberación; la propiedad no verificable sigue rechazándose.

- Guardas explícitas de asignación para recuperar un Work único: techos enteros positivos
  declarados por el autor, solo incrementos y aprobación separada por CLI/consola. Conserva
  identidades Execution/Run/checkpoints y audita argumentos efectivos, código, recursos y aprobación.
  Mantiene entradas/datasets/políticas/publicación y exige soporte del worker antes del envío.

- Selección nativa de bibliotecas por proceso antes de arrancar Python, común a preparación,
  reutilización, capas, supervisor e hijos. Verifica Torch/SciPy en ambos órdenes y bibliotecas
  C++/GCC realmente cargadas; procedencia en bootstrap/Job/Run. Conserva concesiones GPU,
  drivers y aislamiento de herramientas, sin cambiar imports, rebajar paquetes ni rutas globales.

- Publicación gestionada en prefijo estable: Conda/venvs se instalan y verifican en destino y solo
  después se publica atómicamente el recibo de listo. Otra identidad de publicación permite
  reconstruir sin tocar entornos activos/recuperables, migrando recibos congelados en lectura.
  Fallos con diagnóstico redactado y limpieza por GC con referencias; distingue herramienta
  ausente, lanzador/intérprete roto y política de versión incompatible. Se mantiene APBS código 13.

- Sondeo nativo común a bootstrap, envío y reutilización: APBS 3.4.1 `--version` admite código 13
  solo con banner coincidente y paquete propietario verificado. Recibos con evidencia del sondeo
  y errores con argumentos/códigos/diagnósticos acotados, sin omitir integridad ni inventario exacto.

- Recuperación encadenada de Works con inputs acotados: valida propietario/bundle de cada Attempt
  y su linaje aceptado, conservando bindings originales, Runs y archivos. Comprobación del helper
  del worker antes del envío para evitar ejecutar con una implementación antigua tras un preview nuevo.

- Recuperación versionada de inputs acotados renombrados por staging: verifica bytes/roles contra
  recibos originales y reconstruye hashes históricos en preview, dependencias y worker, sin tocar
  Runs/checkpoints ni aceptar cambios reales de contenido.

- Referencias duraderas de recuperación entre fallos/cancelaciones y revisiones aceptadas;
  preview/reparación exacta desde artifacts con `jobs recovery-dependencies`, fuentes/política
  explícitas de mapas y bloqueo ante observaciones ausentes. GC distingue bytes/cadenas
  protegidos. Cooldown HTTP compartido con Retry-After numérico/fecha y hints JSON declarados.

- Recuperación nativa de Works secuenciales en CLI y consola: conserva pasos y outputs completados,
  reintenta hijos pendientes con sus checkpoints originales y muestra planes por paso sin mutación,
  manteniendo propiedad, presupuestos, reconocimiento de código y protección ante limpieza.

- Contraseña de un solo uso para réplica directa de datasets: prompt CLI/modal ocultos,
  host keys estrictas, transporte nativo opcional y entrada efímera por pipes del Job supervisado.
  Sin persistir contraseñas ni probarlas en sentido inverso, reintentar automáticamente o cambiar
  a relay; el Job del origen continúa sin controlador tras el acuse.

- Recibos científicos compartidos con `Work.validate_dataset` y DatasetValidationCache: primera
  verificación exacta, claves por contenido/código/contrato/runtime, reutilización entre semillas
  solo con metadata, validación concurrente única y leases GC. Sin saltarse integridad ni
  interceptar validadores del consumidor; POSIX y DatasetArtifact v2 local sellado.

- Ejecución secuencial nativa opcional de Works/Studies con `lf run --queue`, tickets FIFO
  persistentes en destino, consulta `lf queue` y selección/tabla de cola en consola. Supervisores
  preparados ejecutan ciencia de uno en uno, conservan predecesores/GC, cancelación y límites/grants.
  Los Trials/seeds de cada Study admitido mantienen su paralelismo normal; la cola no serializa Runs.
  Solo clusters POSIX directos, sin fallback SLURM/Fleet ni promesa de renovar reservas. El PC
  solo se necesita hasta terminar preparación y hand-off al proveedor.

- Runtimes Python científicos aislados declarados en metadata del proyecto y preparados por
  bootstrap/envío nativo, sin instalar allí LF ni dependencias consumidoras. Pins/fuentes/ABI
  explícitos, bundles de scripts, preflight/argv público, grants GPU conservados, límite CPU,
  cancelación, procedencia y protección GC/recuperación. La aceptación CPU temporal autorizada
  carga el checkpoint base SLAE revisado; CUDA y el adaptador científico siguen pendientes.

- Bases de dependencias inmutables reutilizables y capas de código exacto para entornos managed;
  `clean --environments-only` sin exigir cuota, estimación física/enlaces duros y `storage repair`
  explícito/auditado con selección y confirmación en consola. Referencias desconocidas acotadas,
  prueba de controlador/instaladores en sus hosts, leases hasta el hand-off y refrescos de storage
  solo de metadatos, conservando evidencia científica/recuperación y prefijos antiguos.

- CSV/TSV configurable e incremental, prefijos gzip, columnas tipadas versionadas, operaciones
  tabulares y presupuestos globales/raíces permitidas/staging temporal de preview. NPY mmap y
  prefijos NPZ C-order sin materializar todo. SQLite nativo read-only/snapshot y escritura atómica
  insert/upsert/replace validada; PostgreSQL/Psycopg opcional/perezoso con referencias de credenciales
  del host/TLS/cursors de servidor. Autorización operador para escribir, procedencia honesta de
  fuentes mutables/prefijos, contratos de efectos y auditoría de composición/modelos estructurados.
  Schema instalado ClusterProfile y resolución efectiva nativa; sin cambiar concesiones/proveedores
  GPU. Contratos bilingües, fixtures sintéticos y wheel instalado offline; sin editar consumidores.
- Contratos públicos de operaciones científicas mediante `lf catalog`/OperationCatalog sin
  importar modelos al descubrir, fábricas portables y exports neuronales perezosos selectivos.
  Muestras multiactivo identificadas, lectura/preview acotados, padding/grafos disjuntos y scaler
  aislado por train/fold. ETL Python con publicación/checkpoints nativos, descarga cancelable con
  checksum/referencias de credenciales, estimadores sklearn opcionales y persistencia skops
  revisada. Ejemplos CPU de dataset→dos entradas→sweep/HPO, contratos bilingües y wheel reproducible
  del árbol local. Sin intérprete de grafos, otro registro/trainer ni cambios en proyectos consumidores.

- Revisión explícita de huellas SSH de primer acceso entre clusters en consola Dataset y comando
  nativo `datasets trust-ssh` preview/apply. Fija las claves SHA256 aprobadas en el host iniciador,
  conserva confianza previa y rechaza claves cambiadas/revocadas; repite preview antes de confirmar copia.
- Diagnóstico de rutas de datasets con sondas SSH efectivas/acotadas de envío y descarga directa,
  Jobs alojados en destino, consentimiento explícito para relay y ruta aprobada fija. CLI/consola
  separan estado confirmado, antigüedad de observación, avance de bytes y fases de verificación/
  publicación; EOF/BrokenPipe y diagnóstico redactado del extremo sobreviven al cierre de streams.
  La consola permite Direct only (predeterminado en origen remoto), Auto y Relay; un preview
  bloqueado muestra diagnóstico legible y no acepta silenciosamente una copia alojada en el portátil.
- Jobs persistentes de replicación Dataset en CLI y consola: copias directas supervisadas en origen
  continúan sin controlador; relay local continúa al cerrar LF. Estado/progreso/logs e historial
  Transfers, deduplicación exacta y reconciliación de colocaciones verificadas al reconectar.
  Relay explicita dependencia de PC/red; sin Work científico, claim GPU ni motor de copia paralelo.
- Composición pública de operadores: modulación firmada GCN/GraphSAGE sin cambiar grados;
  etapas mensaje/agregación/actualización GIN/GINE/ECMP/PNA; cierre completo de fuentes radiales,
  inyección de bases y control diferenciable de caminos tipados DimeNet. Constructores, ecuaciones
  por defecto y claves de estado conservados; guardia de scores contempla promoción bajo autocast.
  Sin políticas específicas de un consumidor.
- Encoders/bloques genéricos GINE, NNConv completa/por bases, SchNet radial, estados polares
  persistentes GVP/PaiNN, interacciones DimeNet bilineales y DimeNet++ factorizadas con bases
  Bessel/armónicas, y atención estructural global acotada inspirada en Graphormer. Topología y
  geometría explícitas, extra opcional `graph-directional`, contratos EN/ES y ejemplo sintético;
  sin gates, datos ni política científica específicos de un proyecto.
- Bloques FGW cuadrados/rectangulares acotados con recovery mediante Work.resume_map nativo,
  identidades numéricas, comprobación de corrupción, diagnóstico y NaN/errores parciales explícitos.
  Baricentros POT reales con pesos de soporte/objetos, multistart reproducible, medidas relacionales
  de diagonal no nula y evidencia separada de cambios del backend y objetivo/acoplamientos finales.
  Regresiones numéricas y de recovery nativo probadas con POT 0.9.6 y 0.9.7.post1 en destinos
  temporales. Las fases científicas restantes no se presentan como terminadas.
- Algoritmos científicos, primeras etapas verificadas: disimilitudes precalculadas públicas para
  DBSCAN/HDBSCAN/Agglomerative compatible y silhouette; árboles H0 de superniveles con mesetas,
  pertenencias exactas por umbral y selección explícita de regiones estables; calibración nula
  empírica por objeto/grupo y bootstrap percentil agrupado/estratificado. APIs NumPy diferidas,
  ejemplos sintéticos y benchmark. La ampliación completa de FGW/prototipos/mezclas sigue pendiente
  en el registro de aceptación.
- Distancia Fused Gromov–Wasserstein q=2 balanceada y genérica mediante POT opcional
  (`lambdaforge[optimal-transport]`): objetos ponderados, atributos vectoriales o definidos por el
  proyecto, distancias precalculadas, inicio factible y acoplamiento/diagnóstico de convergencia
  local. Reserva densa protegida, sin lógica específica de aplicación ni clustering.
- Un manual público con índice por idioma: guías integradas como capítulos y auditorías históricas
  conservadas en el registro interno. Enlaces del repositorio, agentes, Skills y paquete actualizados.
  Estrategias y contratos/resultados de clustering separados por clase, conservando importaciones.

- Ampliación exacta de sweeps fijos condicionales y puntos selectivos `sweep.include`. Deltas nativos
  `sweep.candidates` conservan claves inactivas ausentes, controles, seeds y evidencia, sin generar
  productos cruzados extra. Preview estricto bloquea parsers antiguos; el modo revisionado permite
  despliegue nativo actual revisado, sin modificar el prefijo inmutable anterior.
- Ampliaciones revisionadas útiles: origen dirty o código distinto no exige fingir equivalencia.
  Revisión actual de código/runtime conserva Runs anteriores, delta exacto, identidades y gasto;
  se vuelve a fijar código antes/después de preparar el Job y se acredita identidad/diseño reales
  del host hasta recogida/retry. Historial unificado, análisis nativo y HTML
  separados por revisión, sin mezclar medias de seeds incompatibles. `--code-policy strict` mantiene
  la puerta anterior para quien exija equivalencia demostrada.
- UX incremental: ayuda por tareas derivada del parser real, completion opt-in Bash/Zsh/Fish,
  export de schema instalado, explicación estática de campos y diff nativo descriptivo.
  Scaffold deriva nombres seguros y rutas reales. Inspect/diagnose/watch de lectura reutilizan
  catálogos/diagnóstico nativos; filtros locales Work/Study conservan navegación exacta y snapshots
  iguales. Doctor/context y registro Codex oficial revisado distinguen disponibilidad/registro
  de handshake. Dos Skills añaden workflows concretos. Reforma amplia MCP/HTML/búsqueda global
  y aceptación externa siguen pendientes.
- Páginas derivadas JSON/CSV `results table` con selectores exactos de métricas/Run/Trial,
  procedencia, último/todos los Attempts, snapshots censurados y paginación que detecta cambios.
  Destinos explícitos nuevos fuera de evidencia Run; no se leen bytes de artefactos ni se recalcula
  análisis ni se modifica export/import científico.
- Ampliaciones nativas de sweeps fijos: editar YAML original, revisar conservados/nuevos y ejecutar
  solo el delta. Entornos gestionados CPU/GPU conservados en el mismo destino, revisiones inmutables
  sucesivas, StudyAnalysis/HTML acumulados con procedencia, agrupación en consola, retry nativo del
  delta y export de colección de lectura reutilizan servicios existentes. Snapshots fijados, Job
  idempotente, reconciliación anterior al Job y retención conservan identidad/coste. Preview de lectura;
  extensiones exploratorias no son confirmación retroactiva. Fleet, migración y diseños adaptativos/
  automáticos siguen fuera del contrato inicial.
- Observación GPU ligera compartida con NVML oficial opcional, helpers acotados, caché UID/host
  y backoff por dispositivo. Arranques shared/command coordinan compromisos UUID GPU/MIG,
  fairness y rechecks nativos; RAM/CPU física y cgroup tienen calidad explícita. Perfiles
  `resource_safety`, informes sanitizados de evidencia guardada e historial operativo comprimido
  acotado. La reforma amplia sigue en curso, sin afirmar validación real del centro.
- Pestañas nativas `html_bundle` conservan assets completos con manifiesto atestiguado y API
  lazy del navegador. Visor loopback de lectura trae solo el asset elegido por transporte
  existente; export/import conserva todos los bytes. HTML autocontenido sigue disponible y
  assets ausentes/corruptos producen errores de presentación explícitos.

### Corregido

- El borrado de Works remotos terminales verifica el Python del colector antes de previsualizar
  o aplicar y puede usar otro intérprete compatible ya provisionado para el clúster. Si ninguno
  sirve, devuelve instrucciones de recuperación estructuradas y conserva el historial afectado.

- En clústeres de ejecución directa, un entorno de proceso inaccesible ya no
  deja todo el inventario de Works y Studies en estado desconocido. Si no se
  puede verificar la propiedad, la recuperación y limpieza del Job afectado
  siguen bloqueadas.

- Los datasets publicados por un Work ya no requieren reconciliación local para validarlos o usarlos
  en el clúster que los publicó. CLI y consola comprueban la copia de destino y conservan su identidad
  hasta el arranque del worker, sin copiar archivos ni adoptar versiones en conflicto.

- La materialización de productos envía las APIs nativas con checksum en una cápsula temporal
  aislada. El Python del destino no necesita tener LambdaForge instalado y conserva los entornos
  científicos anteriores. La provisión de Python respeta la política del clúster; el lector no
  instala dependencias científicas con pip ni reserva GPU. Los resultados históricos siguen
  requiriendo sus APIs nativas. Una operación fallida nunca se repite con otro intérprete.

- Bootstrap/preflight de herramientas aisladas ya no importa pip en el intérprete científico,
  evitando el conflicto distutils/setuptools al cargar Triton CUDA. Probe de metadata y validación
  PEP 440 desde LF conservan checks de paquetes/VCS/inventario/ABI/grants sin sustituir entornos
  inmutables, degradar paquetes ni modificar entradas consumidoras.

- `lf retry` y **Recover Work…** conservan Execution/Run originales y checkpoints gestionados
  de un Work único fallido/interrumpido, sin estado HPO ni una nueva Run científica. Preview de
  metadata independiente de preparar entornos, con propietario/nuevo Attempt, archivos, código y
  CPU/RAM/tiempo efectivos revisados. Normaliza nombres implícitos de staging sin omitir identidad
  científica/entradas; mantiene hash del YAML, locks, referencias GC, Attempts y publicación completa.
- La importación distingue la identidad original inmutable de la revisión de recuperación
  auditada. Las huellas diferentes requieren current-code e historial nativo sellados
  coherentes; la evidencia sigue siendo de solo lectura y no se reescribe su procedencia.


- Entmax15 conserva su forward disperso exacto y usa el backward analítico del simplex sobre
  el soporte, evitando gradientes NaN por raíces cero de umbrales no seleccionados y empates.
  Sin sustituir por softmax, suavizar con epsilon ni reparar gradientes en silencio. Regresiones
  CPU/CUDA de tipos mixtos, máscaras menos infinito, Jacobiano y diferencias finitas.
- La inferencia GPU deja de realimentar pronósticos anteriores como historia independiente y de
  aprender demanda de workers que todavía no asignaron CUDA. Resultados registrados y trayectorias
  censuradas siguen separados; sondeos repetidos no alteran recursivamente la distribución y la
  predicción puntual describe los prefijos medidos sin inventar picos completos. Admisión muestra
  Runs materializadas/no materializadas, duración y motivo del planner; conserva memoria física,
  límites OOM, exploración protegida y runtimes inmutables.
- La preparación recupera locks de entorno/runtime huérfanos solo tras demostrar que murió/se
  reutilizó el proceso del controlador y que no queda un instalador remoto del prefijo. CAS bajo
  lock GC nativo, conservando propietarios vivos/ajenos/inciertos y todo contenido del entorno.
- Streams SSH con contraseña usan lectores Paramiko realmente binarios: la cabecera ya no se
  entrega como texto a un receptor de bytes. Diagnósticos separan la aceptación de fingerprints
  de la autorización SSH no interactiva necesaria entre clusters.
- Atribución GPU durante inicialización CPU: un inventario completo/reciente permite observar cero
  sin asignar reserva del driver/memoria ajena a la Run. Inventarios incompletos/antiguos, PID
  reutilizado y bytes desconocidos o contradictorios conservan tratamiento prudente; no cambia la
  admisión física, las reservas futuras ni la política de vía protegida.
- Telemetría de recursos acepta parámetros JSON inmutables anidados sin romper `persist_active`:
  FrozenJsonMapping admite reconstrucción dict por iterable de pares y evidencia activa/terminal,
  admisión, ledgers y trazas serializan campos portables sin reconstruir contenedores con asdict.
  Inmutabilidad, valores e identidad intactos; sin eludir monitorización/admisión GPU ni recovery.
- Rutas de solicitud/almacenamiento local fijadas antes de preparar replicaciones independientes:
  raíces locales relativas funcionan tras cambiar el cwd del supervisor; rutas remotas intactas.
  Estado/historial fallidos muestran causa del worker acotada/redactada y acceso al log incluso
  sin progreso/resultado, manteniendo identidad y protección de reintentos.
- Acotada la realimentación del posterior de memoria GPU y las entradas de convolución; el modelo
  compartido recorre eventos CDF una vez, sin ordenar miles de puntos repetidamente. Los Studies
  largos ya no atascan recogida/cierre y dejan un worker CUDA ocioso bloqueando una GPU libre.
  Compresión conservadora hacia arriba conserva masas extremas y pesos residuales; se mantienen
  controles de memoria física, permisos GPU, concurrencia y OOM.
- Reconciliación de compromisos GPU de startup huérfanos tras eliminar el directorio del Job
  antiguo: exige controlador muerto/reutilizado e inspección nativa completa sin procesos del Job.
  Descendientes vivos, propiedad incierta y registros existentes corruptos mantienen protección.
  Un Job eliminado ya no bloquea indefinidamente el primer entreno de una GPU vacía.
- El dispatch ya no bloquea un Study totalmente inactivo por calcular la cuota elástica sin RAM
  de auxiliares y contarla después al lanzar. La medición fresca del árbol completo limita solo
  cuotas nativas derivadas, sin quitar controles físicos/cgroup ni agregados. Avance real plano
  cierra rampas iniciales antiguas y permite promover pruebas de packing; residentes estables usan
  envolventes terminales válidas sin eliminar riesgo de cola rara. El check final GPU conserva
  contexto de hermanas/exploración y evidencia WAIT. Los vetos al lanzar son visibles en telemetría
  e historial deduplicado, sin confundirlos con falta de memoria GPU.

- Preparación de ampliaciones con mucha semántica de métricas: huellas canónicas por campo
  sustituyen metadatos crudos en argv SSH sin perder comprobaciones exactas. Retry anterior a
  Execution conserva delta/serie revisados y pin de envío; la búsqueda local de recuperación
  no confunde una Execution de otro Study con esta preparación fallida.

- Ampliación de sweeps conserva el orden original de Trials: ordenar claves JSON ya no provoca
  falsos cambios de identidad al inspeccionar evidencia. Snapshot propio contrastado exactamente
  con configuración congelada, huella y Attempts; el paginado remoto conserva su orden. No se
  eluden controles de compatibilidad de código o entorno.
- Recovery GPU comprobado de tres dispositivos pedidos a uno concedido por `gpu exec` para
  diseños adaptativos, seeds repetidas y sweeps, conservando evidencia completada y coste.
  Una visibilidad CUDA explícitamente vacía/deshabilitada ya no se convierte en índices físicos
  en modos directos; dispatch CPU no necesita concesión GPU.
- Los leases GPU exteriores y la visibilidad del hijo usan UUID GPU/MIG; los leases CPU/GPU
  tienen scoping host/boot en homes compartidos. Propietarios antiguos ambiguos quedan protegidos
  con feedback de espera, no se borran por PID locales ajenos. Los temporales de archivo
  interrumpidos ya no impiden compactaciones operativas posteriores.
- Configurar claim/release genérico no autoriza mutar reservas sin propiedad acotada: se usa
  wrapper/concesión manual del proveedor y el claim automático inseguro se rechaza antes de
  ejecutarlo. Capacidad/atribución MIG no se duplica entre padre e instancia; un PID reutilizado
  no recibe cambios nativos de afinidad.
- Recovery tras reinicio verificado del host no confunde sesiones de acceso nuevas con
  descendientes de Jobs anteriores al arranque. Marcas vivas y propietarios posteriores
  inciertos siguen protegidos; preview no cambia registros científicos.
- MCP marca errores con `isError` y diferencia aprobación caducada/obsoleta/consumida,
  incertidumbre de proveedor y fallo interno. Payloads declarados se validan y anuncian con
  esquemas por operación mediante API pública del SDK, sin cambiar managers privados.
- CI de agentes usa virtualenv aislado; pruebas de dependencias/fallo offline no dependen del
  SDK ambiente. Se normaliza formato del repositorio sin cambios de AST.
- Resume Study mantiene aprobación de cambios de código y feedback de bloqueo junto a los
  controles, incluso en planes largos. Pulsar sin aprobación/validación explica el motivo;
  cambiar la casilla no elude validación en curso y confirmar envía una sola recuperación.
- Recovery de Study no confunde procesos SSH/PAM inaccesibles ajenos con workers vivos posibles.
  La sonda usa evidencia de vida/sesión por Job y un único inventario compartido; supervisores
  vivos, huérfanos marcados y propietarios realmente inciertos siguen protegidos. Preview de
  lectura conserva Runs exitosos e identifica el Run fallido exacto que se reintentará.

### Añadido

- Cancelación de Job exacto del proyecto con OPERATE, ApprovalService humano firmado y
  JobService nativo: preview puro, apply único, revalidación de propietario y evidencia conservada.
  Envío/recovery/borrado/Fleet como agente siguen no soportados.
- Descubrimiento técnico bilingüe determinista con permisos/origen/frescura/errores; adapters
  nativos de resultados y acciones Job. Las 24 Skills incluyen procedimientos/casos específicos,
  comandos comprobados con parser y nombres reales de fachada; controles de aprobación fijos.

## [0.19.0] - 2026-10-11

Fundamentos nativos para agentes y fiabilidad operativa sobre el modelo de ejecución existente.
Esta versión incluye las capas disponibles, no la reforma integral terminada: siguen pendientes
las mutaciones científicas aprobadas, búsqueda semántica, vinculación de vaults externos y parte
de la aceptación de extremo a extremo; consulta `docs/ai/IMPLEMENTATION.es.md`.

### Añadido y corregido

- Fundamentos para agentes: fachada tipada fijada al proyecto, catálogo acotado y MCP stdio
  opcional con SDK oficial; las mutaciones científicas continúan deshabilitadas.
- Aprobaciones humanas de notas firmadas/caducables, revisión CLI/Console, apply único bajo lock y
  auditoría; sin autoaprobación del agente. Instalación opcional explícita conserva archivos del proyecto.
- MCP HTTP loopback emparejado, verificación de token/proyecto/Host/Origin por petición y límites;
  aceptación real de descubrimiento/llamadas Codex con configuración temporal aislada.
- Contratos de modelos y recetas instalados sin Torch; consultas nativas perezosas de Run/productos/
  recursos/notas relacionadas sin descarga automática de modelos o artifacts.
- Memoria Markdown con referencias exactas, índice FTS reconstruible, conflictos de revisión,
  Obsidian sin escritorio y panel de consola para estado, preparación y búsqueda.
- ZIP de notas con bytes/checksums exactos y aprobación separada; auditoría de revisiones paginada
  por bytes. Trece prompts MCP y recursos acotados por toolset, sin duplicar evidencia científica.
- Diagnóstico Obsidian pasivo; prueba CLI/apertura requieren acción local explícita y no cambian
  preferencias. Markdown headless sigue funcionando sin aplicación/CLI.
- 24 Skills empaquetadas, guía de consumidor y sync preview/apply que preserva archivos
  personalizados. AGENTS raíz breve; contratos extensos conservados y aceptación pendiente explícita.

- Un Job histórico corrupto ya no convierte en UNKNOWN/degraded todos los Works/Studies del host.
  Inventario conserva los Jobs válidos y muestra fallos acotados por Job; no adopta entradas no
  verificadas ni permite recovery por ellas. La siguiente consulta válida limpia el error anterior.
- Las sondas directas recopilan métodos y auxiliares por nombre desde una sola lectura de código,
  evitando perder `_required_mapping` al actualizar fuentes con una consola/monitor aún abierto.
- Auditoría guardada paginada con `lf jobs recovery` y **Recovery history** de consola: inspección
  explícita y apply rechazado conservan ID/causa aunque no exista nuevo Job. Diálogo persistente
  de fallo con logs, historial y el mismo plan, sin avisos repetidos de sondeo.
- Cargar Runs reutilizados, cambiar totales o observar pérdida/fallo no acredita progreso de
  recovery. SLURM consulta accounting acotado tras fallo de transporte en cola, sin mostrar
  detalles obsoletos ni inventar confirmación si accounting está vacío.
- Excepciones genéricas de consulta repetidas no acreditan desconexión; errores tipados de conexión
  y autenticación conservan su diagnóstico nativo diferenciado.
- Carga/sustitución de checkpoints rechaza registros corruptos o Execution/Run ajenos antes de tocar
  bytes, conservando Attempts anteriores del mismo Run lógico.
- Sondas monitor/consola coordinadas por proyecto/proveedor sin actualizar relojes de caché;
  Jobs SLURM independientes. SMTP lento no bloquea incidentes ni confirma transiciones nuevas.
- UNKNOWN con pérdida confirmada reciente no bloquea su propio recovery; otros Jobs y checks de
  propiedad siguen protegidos. Resolver incidente del origen exige progreso científico posterior
  a una recuperación auditada y conserva el fallo histórico.
- Salud/frescura operativa separada de ciencia, incidentes persistentes deduplicados y monitor
  independiente: CLI health/incidents/monitor, panel de consola, instalación systemd-user
  preview/apply y SMTP TLS opcional mediante referencias seguras.
- Retry single-host con YAML trasladado (`--config`), comprobación semántica contra origen,
  hash fijado y petición auditable enlazada a fases/eventos Job. Recovery Fleet sigue pendiente;
  no se simula como otro runner.
- Cadencia/retención terminal optativas de checkpoints, propietario/paso/fecha, inventario con
  verificación en host y preview/tabla sin descargar pesos ni prometer continuar epoch.
  Diagnósticos nativos distinguen hechos del scheduler de causas desconocidas.
- Fallos del proveedor no parecen inventarios vacíos ni running fresco: verificación real de
  identidades/marcadores, razones SLURM y contabilidad incierta, orden/locks para conservar última
  confirmación y cancelaciones. Preparación/correo fallidos muestran resultado durable acotado.
- Guía bilingüe operativa/de emergencia y registro honesto de aceptación incluidos en paquete.
- Sonda directa sin exigir LF instalado en su intérprete. Metadata interna no simula checkpoint;
  retención modificada se comprueba antes de limpiar.

## [0.18.0] - 2026-10-09

Resultados de Work de primera clase, dependencias históricas exactas y productos científicos
independientes, reutilizando ejecución, resultados, publicación y evidencia portable existentes.

### Añadido

- Visores e informes offline de evidencia de Works ordinarios: Run/Attempt exactos, métricas/logs
  acotados y diferidos, outputs/checkpoints, HTML aislado y procedencia. Import/export nativo de Work
  sin convertirlo artificialmente en Study.
- ResultInput histórico fijado y referencias humanas a productos publicados, diagnóstico de nombres
  ambiguos, índices compactos y selección tipada al lanzar desde consola sin editar el YAML.
- Promoción explícita de outputs de Work y recuperación exclusiva de publicación; materialización
  comprimida preview/apply con verificadores nativos, reutilización exacta y controles en consola.

- Gestión explícita de conflictos Dataset: `datasets adopt` elige referencia verificada byte a byte,
  retirar/borrar una copia por content ID exacto pese a otras identidades y Manage copies en consola
  con preview/confirmación y feedback visible. Archiva declaraciones bajo lock, protege consumidores
  activos/rutas gestionadas, retira entradas vacías y conserva evidencia histórica.

- Réplica nativa comprimida de datasets: CLI preview/apply con rutas auto/direct/relay y consola
  con selección, confirmación y progreso en segundo plano. Prefiere SSH directo fiable; fallback
  tar/gzip por conexiones autenticadas del controlador sin archivos intermedios locales. Verifica
  ambos extremos, staging/admisión segura en destino y publicación inmutable bajo lock; registra
  ambos índices y reutiliza destinos exactos. Los conflictos siguen siendo errores.

### Corregido

- Export de Jobs locales localiza el Execution del proyecto mediante configuración registrada y
  atestación exacta del Job, sin asumir que toda la evidencia está bajo su workspace preparado.
- Informes HTML de Work aplican el aislamiento nativo de Study, bloqueando también la navegación
  externa del iframe y conservando scripts autocontenidos y el dashboard compartido de métricas.

- Export/análisis de Studies admite valores finitos estructurados (listas y mappings, incluidos
  límites condicionales de escalares aprendidos). Cobertura y efectos agrupan mediante claves JSON
  canónicas y conservan parámetros originales, identidad científica exacta y evidencia completada,
  evitando `TypeError: unhashable type: 'list'`.

- Import de Study admite agregados nativos verificados superiores a 64 MiB sin relajar inventario,
  checksums ni procedencia. Studies ofrece Import Study con explorador, feedback y confirmación.
  Los snapshots importados aparecen en Studies/Overview mediante índices locales compactos, con
  navegación lazy de trials/seeds/curvas/logs/artifacts, sin contactar con el cluster original ni
  habilitar recovery ejecutable. Reaplicar imports antiguos actualiza solo su presentación y
  conserva evidencia y recibo original.

- Inferencia pareada automática en orden persistido de adquisición y solo bloques continuos
  completos (`paired-pm-eb-cs-v2`), conservando evidencia histórica. Recovery restaura el compromiso
  anticipado existente y no abre otro bloque especulativo. Coordenadas/inventarios contradictorios
  fallan de forma segura. Conclusiones no heredan estabilidad de otra hipótesis; soporte predictivo
  y resolución formal quedan separados y una ejecución incompleta no implica conclusión formal.
  Nuevas regresiones, integración, calibración y auditoría bilingüe con alcance pendiente explícito.
  Finalización y recovery comparten obligaciones de bloques comprometidos: completar el inicial
  no oculta celdas anticipadas pendientes. Preview remoto sigue autocontenido incluso sin runtime
  instalado en el Python del sistema.

- Primera base de reforma: clasificación operativa compartida, actividad/evidencia/salud separadas,
  historial físico conservado durante retry, contadores acumulados y protección frente a respuestas
  antiguas. Errores CUDA genéricos ya no parecen OOM recuperables; retry en espera no ocupa un slot
  activo. Registro bilingüe explicita los pendientes de la reforma de productos/Fleet.
  Finalización nativa usa últimos resultados lógicos y deuda de composición, conservando historial.
  Previews de storage/clean ya no crean raíces, locks ni leases; apply conserva revalidación y locks.

- Inventario de datasets descubre todas las ubicaciones en la consola sin modificar registros ni
  ocultar identidades divergentes. Preflight, contratos científicos, verificadores del proyecto y
  publicación de candidatos conservados mantienen checksums exactos. Publicación fallida conserva
  artifacts/checkpoints y candidatos; equivalencia no sustituye versiones. Guía ES/EN y WISDOM.

- Builds de runtime Python comparten con entornos la adquisición atómica de propiedad frente a GC;
  heartbeat/liberación acotados no sustituyen propietarios inciertos ni ocultan fallos de preparación.
  Prefijos completos inválidos se conservan, no se eliminan bajo Jobs que podrían referenciarlos.
  Un controlador obsoleto muerto no permite eliminar temporales usados todavía por hijos pip/Conda.

- Studies coordinados fijos/pareados cuentan Attempts físicos persistidos por el coordinador, no
  solo archivos locales. El marker de entorno se adquiere atómicamente con GC, también al reutilizar.
  Pruning conserva referencias recuperadas/unknown y prefijos incompletos; ausencia de un PID local
  no permite recuperar reservas de otro host.

- Recuperación nativa/en consola para Studies de seeds repetidas y sweeps fijos sin exigir estado
  adaptativo: conserva Runs correctas, reintenta solo las incompletas como nuevos Attempts y mantiene
  evidencia, fallos y presupuestos gastados. Dry-run explica el plan sin descargar artefactos.
  Restaurar un checkpoint no implica continuar una época sin soporte explícito del Work.

- El paralelismo de Studies con seeds repetidas usa sus Runs obligatorias, no un presupuesto de
  un candidato. Jobs directos compartidos no reservan exclusivamente todas sus GPUs: locks breves,
  comprobación actualizada y separación de arranques entre Studies, preferencia por GPUs sin
  cómputo y conservación del best-fit. La espera por entorno cubre la instalación y la limpieza
  opcional se pospone con leases activos. Se mantienen límites CPU/RAM y concesiones/exclusividad GPU.

- Analysis de sweeps condicionales usa el espacio del StudyDesign persistido, también en lecturas
  vivas de entornos worker antiguos e inmutables. Evidencia insuficiente por rama no provoca una
  media vacía; los diagnósticos remotos acotados conservan la excepción final.

### Añadido

- `DatasetEquivalenceCertificate` sella la comparación nativa completa como ScientificReport
  versionado en el mismo ProductRegistry: IDs exactos de referencia/candidato, ciencia/verificador/
  política/evidencia explícitos y provenance operativa separada. No certifica datos no resueltos,
  corruptos ni científicamente distintos. No fusiona identidades de bytes, infiere transitividad ni
  cambia resolución dataset Work ordinaria; resolución YAML por contrato sigue pendiente.

- Contratos/registro de productos inmutables, promoción de archivos independientes verificados y
  `lf products list/show/provenance/consumers/verify/publish/export/import/select/decide`. Conserva origen y attestations,
  rechaza corrupción e importa idempotentemente sin ejecutar Studies. StudyDecision nativa conserva
  selección final y Analysis compatible sin refit. Inputs Work tipados fijan contenido/contrato y
  Attempts reales registran consumo; catálogo de worker propio del proyecto y preflight remoto de
  metadata. Un Study individual declara publicación nativa con feedback acotado, fallos conservados
  y retry solo de publicación bajo locks. Export Study de un host incluye bundles publicados;
  `lf import PACKAGE [--apply]` verifica inventarios completos y registra evidencia original read-only,
  sin ejecución ni refit de Analysis. Products en consola pagina metadata/auditorías y permite
  verificar/exportar e importar Studies con confirmación y feedback. Faltan espera/replanificación
  e import/export Fleet completo. ModelSet local
  agrupa/ordena snapshots evaluados con constraints/empates, promueve solo pesos elegidos y no
  sustituye su evaluación por best/last de una Run. Raíces file/cache/checkpoint
  diferidas; leases de workers activos conservan protección GC. Guías bilingües detallan pendientes.

- Borrado local de resultados verifica ownership y estado terminal, serializa import/borrado y
  adquiere el lock nativo del controlador. Snapshots importados en running son evidencia borrable,
  no procesos activos. Retira padres Work propios vacíos sin seguir enlaces; conserva roots,
  contenido ajeno, Executions hermanas y productos publicados independientes.

- Exports Work/HPO/métricas/clustering/Analysis/productos lazy con el mecanismo existente. Ayuda
  CLI y metadata de productos ya no inicializan Torch, runner ni Analysis; ejecución/resultados/
  export cargan sus servicios nativos cuando se necesitan.

- `lf storage status/reconcile`: consulta de cambios sin mutación y actualización explícita del
  inventario diagnóstico. Copias de publicación/snapshots reservan bytes adicionales en el volumen
  destino, intentan GC seguro del mismo volumen si falta espacio y conservan evidencia original.

- Compromisos por filesystem, margen absoluto/porcentual configurable, inodes, presión y admission
  en cola con GC seguro limitado. Workers de scheduler comparten la autoridad; Fleet exige fit
  conocido y SLURM permite mapping de scratch del sitio sin fingir una reserva.
- Quotas/LRU de caches reconstruibles, razones/protecciones por entrada y borrado recuperable tras
  crash. Gracia de checkpoints, pin/unpin y publicación independiente checkpoint→output/dataset
  evitan árboles redundantes: CoW donde exista, copia segura en otro caso. **Clear storage…** confirma
  GC nativo con feedback en segundo plano; editor de storage y resúmenes de presión. Guías EN/ES
  detallan garantías y pendientes de reservas de provisioning/separación de dependencias y código.

- Más estilos HTML en Parameters/Explore y Runs: puntos individuales, líneas escalonadas/áreas,
  violines, comparaciones horizontales, histogramas y distribuciones acumuladas; ejes que identifican
  sus métricas. `outputs.html_section()` declara pestañas interactivas propias y autocontenidas,
  agrupadas por sección y Run e integradas en informes/exportaciones. Lectura explícita paginada,
  artifacts propios verificados e iframes aislados sin conexión cargados bajo demanda.

- Lecturas jerárquicas de Study: solo contadores en colecciones, celdas compactas de Trials,
  seeds/parámetros bajo demanda y evidencia de la Run seleccionada; HPO/recursos precomputados
  separados y Analysis agregado. Filtrado de parámetros y caché post-hoc provisional en el host,
  análisis completo solo al exportar HTML y sin sondeo de vistas padre ocultas. Proyección legacy
  antes de transferir y páginas de 512 KiB para vistas grandes, conservando seguridad por respuesta
  y comprobaciones de generación sin rechazar totales válidos superiores a 8 MiB.

- Gráficos HTML de parámetros con líneas, puntos, barras agrupadas, distribuciones y mapas de
  calor; agrupación automática de escalas solapadas, paneles con rangos compartidos/independientes
  y desviación típica configurable (bigotes, banda u oculta). Ajustes persistentes por informe,
  controles inglés/español y valores originales en hover, sin cambiar HPO ni fabricar evidencia.

- HPO adaptativo Fleet nuevo con el planner central existente. Streams escalares nativos ordenados,
  acotados y ligados a leases exactas, compresión verificada, cursores durables, deduplicación y
  recuperación de appends interrumpidos. Resultados terminales solo tras completar sus métricas.
  Poda nativa calibrada mediante solicitudes dirigidas idempotentes, evidencia protegida y
  espejos verificados para curvas históricas. Repriorización sin lease auditada y frontera
  científica nativa para capacidad admisible libre. Continuación de checkpoints, recovery
  distribuido, co-location y restantes protocolos Fleet siguen pendientes.

- Ruta pública limitada `lf run --on-fleet` y selector en la Consola para Studies fixed/repetidos/
  pareados automáticos. Un coordinador local durable prepara allocations managed persistentes;
  acredita hardware/identidades y offers baseline CPU/GPU propios antes de crear leases. Reutiliza
  planner, ARI, ingestión acotada y análisis único; respeta paralelismo global y la frescura del offer
  del primer miembro mientras consulta los siguientes.
- Show/logs/artifacts vivos/terminales conservan miembro/lease exactos; Jobs miembros no crean Works
  semánticos separados. Cancelación/borrado por familia, protección de historial referenciado y
  rutas del coordinador aisladas; compactación/streams permanecen en su host. Últimas/mejores
  métricas nativas de Runs activos se proyectan sin copiar su historia; logs/curvas seleccionados
  se leen bajo demanda antes de terminar. Se rechazan identidades/rutas ajenas. Un recibo de drain
  corrupto no impide intentar drenar otros miembros. Continuación de checkpoints,
  co-location, recovery/adopción, expansión y export distribuido siguen bloqueados. Retry/export
  no reinician silenciosamente como un solo clúster ni generan paquetes incompletos.

- Adaptadores internos unificados en `PreparedShardExecutor`/`CoordinatedDispatcher`. Entrypoints
  preparados reutilizan ControlPlane/JobService, TLS/wrappers GPU, identidades inmutables y fence
  exacto de envío. Solo reubican inputs file verificados y observan resultados acotados en el host.
  Shards GPU baseline exigen grants propios/hardware verificado. La ruta pública limitada anterior
  añade offers baseline persistentes y stream adaptativo; recovery Fleet sigue pendiente.
- Punto interno único de despacho para planners fixed, paired sweep automático y adaptativo.
  Fleet CPU local preparada usa Jobs ProcessScheduler desacoplados, invocaciones exactas durables
  e ingestión central con un análisis final único; se prueban seeds fijas y refill pareado automático.
  Respeta la retirada de cola no iniciada del planner sin revocar workers ni evidencia aceptada.
  La ruta pública preparada anterior amplía esta integración CPU con streams adaptativos.
- Pausa/reanudación durable v2 del coordinator, reconciliación hasta paused y conservación de leases
  previas al envío. Mantiene reloj/presupuestos originales al adoptar y migra v1 sin alterar evidencia.
  Reconciliar conserva leases no enviadas y reanudar no elude el presupuesto temporal original.
  Este cambio interno aún no habilita comandos públicos pause/resume/adopción.

## [0.17.1] - 2026-10-08

### Corregido

- La recuperación restaura el namespace de seeds original antes de planificar el nuevo Job,
  tanto para seeds explícitas como streams automáticos. Otra carpeta de staging ya no provoca
  un conflicto falso de identidad; cambios reales en entradas/diseño/seeds/código siguen
  comprobándose. Un cambio de código detectado exige reconocimiento explícito antes de enviar
  la recuperación. Logs y retry de consola apuntan al último Job conservando la telemetría propia
  de Trials/Runs anterior; su estado fallido no reemplaza el estado actual de la recuperación.

- Dominios con parámetros JSON estructurados sin errores de hashing. La geometría de recursos usa
  solo evidencia compatible Work/dispositivo y dimensiones actuales; el historial de otros estudios
  no contamina el Study. Los fallos internos de hashing no se presentan como configuración errónea.
- Las leases usan identidad de nacimiento y estados muerto/zombi, conservan propietarios vivos
  aunque cambien argv y bloquean ante propietarios inaccesibles o de otro host. La reutilización
  comprobada de PID permite retirar leases antiguas bajo lock. Los bloqueos muestran lease, host y
  propietario sin afirmar ENOSPC; los reflinks de cero bytes mantienen ownership y margen físico.
- La publicación conserva inventario exacto y declaración antes de copiar. Las solicitudes guardadas
  permiten `datasets publish-candidate` con preview tras un fallo temprano, sin recalcular, aceptar
  fuentes modificadas ni reemplazar versiones silenciosamente. Para resultados antiguos retenidos,
  `DatasetPublisher.prepare_publication` prepara una solicitud explícita.
- El rechazo de envíos duplicados apunta al Job existente exacto y sus logs; mantiene la protección.

## [0.17.0] - 2026-10-04

### Añadido

- Catálogos Fleet y controles preview-first. Base operacional probada para Study coordinado:
  leases exactas por Run/Attempt, placement seguro, reconciliación tras partición/reinicio e
  ingestión idempotente con cuarentena de contradicciones. Aún no está conectada a ejecución Work
  ni HPO predictive: el documento bilingüe de estado detalla los pendientes. No cambia ejecución
  en un cluster ni envíos independientes.
  Una prueba interna de shard CPU fresco reutiliza el dispatcher nativo con invocaciones exactas y
  resultados durables; quedan pendientes integración pública de proveedores, GPU y recovery.

### Corregido

- Rediseñado el HTML offline de Study con Overview inicial, estados exactos, importancia condicional
  contextual, carruseles, hallazgos paginados y gráficos recomendados. Los selectores son desplegables
  buscables con casillas para curvas del mismo gráfico y ejes según unidades. Idioma inglés/español
  persistente y ayudas de interpretación, sin cambiar evidencia ni decisiones científicas.
- Unificada la activación por igualdad/pertenencia y el orden de dependencias entre sweeps,
  muestreadores, modelos y análisis. Se mantienen las identidades antiguas y se omiten argumentos
  inactivos. Las composiciones rechazan políticas raíz ignoradas. Preflight distingue evidencia
  obligatoria, tiempo del scheduler, presupuesto del Study y capacidad GPU directa fiable.
- El HTML reemplaza selectores estáticos duplicados por un selector semántico, simplifica Explore,
  muestra chips e interacciones observadas, prioriza preguntas configuradas ampliables y añade
  categorías jerárquicas. Los diagnósticos científicos se consolidan en Evidence.

- HTML de Study previsualiza ejes/métricas sin guardar, explica vistas vacías y ofrece casillas
  buscables para varias series. Parameters permite cualquier métrica numérica registrada sin
  confundir resúmenes observados del sweep con respuestas modeladas del objetivo.
- Conservada la inicialización científica inmutable fuera de la cola de 25 acciones: el resumen
  vivo reutiliza conclusiones del controlador e informes mantienen margen práctico y geometría
  log/condicional al recargar y exportar.
- El ruido de seeds escasamente observado sigue provisional, con incertidumbre de varianza y
  soporte contextual; la asignación pareada valora su impacto sobre preguntas científicas globales.
- Conservados máximos físicos de GPU muestreados por proceso al salir el worker, sin llamarlos
  exactos. El progreso genérico alimenta el aprendizaje de eficiencia del packing y los bloqueos
  repetidos tienen un resumen compacto con contadores.

### Añadido

- Espacio de investigación: catálogo/perfil inmutable, familias y preguntas declaradas;
  perfiles, redundancia, permutaciones/BY exploratorias y hallazgos de inspección acotados.
  Análisis v8 conserva semántica científica y congela declaraciones antes de ejecutar.
  HTML offline con Research, salud/búsqueda de métricas, gráficas separadas por unidades,
  familias, coordenadas paralelas y vistas con import/export validado. Test y derivaciones
  se rechazan para objetivo/restricciones y se excluyen del discovery provisional;
  no se modifica la lógica de planificación ni decisiones HPO.
- Gráficas observadas parámetro/métrica en HTML de Study: superposición 2D, puntos 3D, mapas
  de calor y superficies numéricas con categorías reales, celdas ausentes vacías, datos
  parciales/podados visuales opcionales y vistas guardadas por fichero. La lógica HPO no cambia.
- Retry inteligente de Studies adaptativos mediante `lf retry` y Resume Study en la consola:
  restaura estado/decisiones/seeds HPO, conserva evidencia válida completa/podada y recupera Runs
  fallidas/interrumpidas desde checkpoints. Cambios de código compatibles requieren reconocimiento
  explícito con revisiones auditadas; GC/borrado y bloqueo entre procesos protegen la evidencia original.
- Continuaciones de fidelidad protegidas para aportar calibración al pruner, sin debilitar sus
  requisitos, y diagnósticos explícitos de estabilidad/ruido de seeds en consola e HTML.

## [0.16.0] - 2026-09-28

### Añadido

- La exportación de Studies captura ahora el Attempt más reciente en cualquier estado. Studies en
  ejecución, cancelados, fallidos o aún sin Execution generan snapshots atómicos con timestamp;
  manifest, CLI y Consola muestran el estado capturado y solo una Execution exitosa se marca final.
- La evidencia remota se transfiere ahora como ZIP64 comprimido; temporales y extracción local se
  sitúan junto al destino elegido y no en el `/tmp` limitado. El ensamblado reutiliza hard links
  seguros cuando comparte filesystem, y la Consola ejecuta el export en background mostrando fase,
  tiempo y tamaño comprimido como progreso global.
- Añadidos perfiles de exportación `default` y `full`. El primero conserva evidencia científica y
  decisiones exactas, curvas reducidas de modo determinista y resúmenes de recursos; el segundo
  mantiene streams crudos, y el manifest registra toda transformación con motivo, bytes y SHA-256.
- Sustituida la regla Hoeffding dominada por el rango por una secuencia empirical-Bernstein plug-in
  predecible, adaptativa a varianza y válida en cualquier instante. Familias frente a referencia,
  top sets prácticos, estabilidad descriptiva, evidencia secuencial formal y lookahead de un bloque
  ordenado por duración quedan separados y persistidos.
- Añadidos leases elásticos de host en dispatch, telemetría CPU/RAM del árbol de procesos y
  rebalanceo de affinity. Los residentes actuales aprovechan la asignación agregada sin superar el
  techo duro y una GPU concedida vacía mantiene una vía segura de admisión baseline.

- Añadidos streams deterministas de proyecto `replicate` y `confirmation` con provenance
  valor/ordinal/rol/versión, override exacto `seeds`, shorthand `replicates` y comando `lf seeds`.
  La permutación de 32 bits es estable por prefijo, sin colisiones en su dominio práctico y válida
  para NumPy/PyTorch.
- Añadida persistencia de `ResolvedStudyConfiguration` y `lf config resolve` en formato humano,
  JSON o YAML. Un YAML mínimo resuelve antes de ejecutar nombre, goal equilibrado, replicación
  mínima uno, pruning, confirmación nueva, parada científica y límites de ejecución automáticos.
- Añadidos candidatos Sobol deterministas e incrementales controlados por convergencia, shorthand
  de métricas registradas, goals de alto nivel y motivos exactos de parada.
- Añadida replicación automática de sweeps por bloques completos compartidos;
  `sweep.replicates` sigue fijo.

- Añadidos `StudyDesign`, `EvidencePlan` y `EvidenceRequirement` first-class. `sweep.space` declara
  ahora un protocolo fijo candidato por seed, con productos condicionales finitos, referencia
  opcional y grids numéricos deterministas con `points`; `search.strategy: exhaustive` normaliza al
  mismo diseño.
- Añadidos YAML adaptativo estructurado (`search.budget`, `space`, `replication`, `pruning`),
  `execution` raíz canónico y `objective.practical_margin`, conservando aliases legacy comprobados.
  Los nombres de parámetros dentro de `search.space` ya no chocan con campos de política.
- Añadido análisis pareado de sweeps con remuestreo por bloques de seed, celdas ausentes explícitas,
  comparaciones con referencia, probabilidad de equivalencia práctica, líder puntual y conclusión
  científica exacta cuya confianza pertenece a esa misma hipótesis.

### Cambiado

- HPO adaptativo separa ahora estabilidad del screening, confirmación real con seeds nuevas y
  backfill científico material. `goal` pondera optimización frente a comprensión sin desactivar
  esta última; converger exige que no quede una acción material y factible, mientras el agotamiento
  duro conserva un motivo explícito que no se llama convergencia.
- El pruning fuerte depende ahora de resolución residual de muestra finita, calidad retrospectiva
  de intervalos/probabilidades y evidencia de podas perjudiciales. Anchors, evidencia mínima,
  confirmación y continuaciones científicas están protegidos; disponibilidad operativa y
  calibración fuerte se persisten por separado.
- El soporte científico distingue cobertura de búsqueda, respuesta terminal y conclusión. Un
  dominio discreto incompleto conserva líderes predictivos del surrogate pero emite conclusión
  exacta `UNRESOLVED` con gaps directos, censurados y solo predictivos concretos.
- La telemetría interactiva usa una proyección compacta versionada, caché por fingerprint y detalle
  lazy del Run seleccionado. El HTML separa ranking terminal comparable del ledger censurado
  completo y muestra interpretación basada en evidencia y parámetros compactos.
- Elevada la versión mínima de PyTorch a 2.3 y alineado NumPy con el runtime de `textual-plot` para
  que una instalación limpia no pueda resolver la combinación incompatible de ABI PyTorch 2.2 /
  NumPy 2.
- Diseños fijos y adaptativos comparten ahora el dispatcher ARI existente. Las Runs del sweep siguen
  siendo obligatorias mientras ARI puede reordenarlas, empaquetarlas, guardar checkpoints y
  recuperarlas; los bloques de seeds equilibrados evitan confundir tratamiento y momento temporal.
- El presupuesto de candidatos limita únicamente propuestas distintas. Tras publicar un candidato,
  `replication.minimum` seeds distintas son deuda protegida; agotar candidatos ya no cancela seeds,
  continuaciones, fidelidades ni confirmaciones obligatorias.
- La telemetría terminal separa `status`, `design_status`, `scientific_status` y `finish_reason`,
  reconcilia identidades en cola y distingue candidatos observados de completos. Un diseño completo
  puede permanecer científicamente no resuelto.

### Corregido

- Evitada la cancelación de Runs fijas o de replicación mínima como evidencia sustituida y que un
  Study terminal conserve Runs en cola. Los anchors iniciales mantienen prioridad de amplitud sobre
  replicación adicional sin debilitar ninguna obligación.
- Eliminadas conclusiones falsas de ganador/equivalencia categórica con identidad ganadora inestable
  y la sustitución de una seed compartida ausente por otra seed del candidato.

## [0.15.0] - 2026-09-23

### Añadido

- Añadidos `lf export ESTUDIO_O_WORK --output DIRECTORIO` y la acción equivalente **Export
  Study…** de la Consola. El servicio de dominio común recupera el Attempt exitoso más reciente,
  local o remoto, en una carpeta portable atómica que no sobrescribe: evidencia exacta de
  Execution/Runs, registros completos de Study/controlador y ciclo de vida del Job, análisis JSON y
  HTML offline opcional, replay de recursos, checkpoints/pesos retenidos y artefactos publicados.
  Un manifest SHA-256 por fichero permite auditarla; temporales y exportaciones parciales se limpian
  ante fallo, mientras datasets, entornos, cachés y bundles staged compartidos siguen como
  referencias de provenance y no se copian accidentalmente.
- Sustituida la gráfica HTML única con todas las curvas de seed activadas por un dashboard de
  métricas autocontenido y responsive. Incluye selector agrupado/buscable con un máximo de cuatro
  métricas iniciales de objetivo/validación, trayectorias originales y normalizadas, barras de
  último valor/cambio, correlaciones en epochs comunes, estadística descriptiva exacta y referencias
  a las épocas mejor/seleccionada sin alterar la evidencia ni requerir red. Los grupos son
  plegables, las paletas de correlación muestran un cero explícito, una relación X/Y arbitraria
  conserva las épocas compartidas y las preferencias del fichero sobreviven al reabrirlo pero se
  reinician al regenerarlo. Study Analysis usa el mismo lenguaje visual para ranking y comparación
  de dos Trials, componentes del objetivo, respuestas/resúmenes por valor, interacciones heatmap/3D,
  cobertura, recursos y findings sin ajustar otro modelo en el navegador. Barras/paneles
  redimensionables, categorías propias solo visuales y gráficas Run/Study guardadas por fichero
  permiten reutilizar nombres largos y análisis recurrentes sin mutar evidencia.
- Añadido `InitialDesignPlan` determinista con anchors protegidos derivados del rank del
  `ParameterSpace`, cobertura discreta/condicional/numérica declarada, información D-optimal y
  separación maximin, independiente del paralelismo físico. El estado acotado de cobertura de
  búsqueda/respuesta, contextos emparejados, probes de valores/celdas y reemplazo de anchors
  físicamente imposibles queda persistido para Consola y automatización. Tras reiniciar el
  controlador se reconstruyen Attempts completados, deuda de anchors y acciones científicas
  pendientes sin repetir Runs ya terminadas.
- Añadido `SCIENTIFIC_CONTINUATION` desde checkpoint: una Run podada puede reanudarse como nuevo
  Attempt del mismo Trial/seed para una pregunta científica posterior sin inventar objetivo final
  ni consumir otro candidato. Añadidos `runs_per_gpu: auto` y `max_parallel: auto` con techo interno
  finito derivado de recursos host.
- Refinada Adaptive Resource Intelligence a v3.1 con estadísticas suficientes incrementales
  invariantes al sondeo, hazard de pico por fases aprendidas, persistencia segmentada exacta de
  WaitRegret, rollback/coste de checkpoint por Run residente y composición conjunta de P(fit) que
  conserva colas. Scheduling consume ahora un contrato `ScientificActionValue` explícito y
  persiste trazas y calibración versionadas y acotadas sin usar el score bruto como moneda.
- Añadidos `lf results replay EXECUTION --policy ...` y la API equivalente de `ResultStore`: el
  replay es factual hasta la primera divergencia y después queda marcado como simulación
  condicionada por la traza. El benchmark informa concurrencia, utilización, tasa científica,
  throughput, clases OOM, rollback/checkpoint, starvation, calibración y error predictivo; lo que
  la evidencia no permite medir queda a null.
- Añadido un único `ParameterSpace` authored para Sobol, sampling adaptive/Bayesian, diseño
  científico, similitud de recursos y Study Analysis, con semántica común logarítmica, ordinal,
  categórica y de inactividad condicional sin cambiar identidades de candidatos.
- Evolucionado el scheduler existente a Adaptive Resource Intelligence v3. Las trayectorias vivas
  aprenden ruido de crecimiento material, actualizan un posterior de supervivencia de pico
  ponderado y consciente de fases y contraen colas raras sin borrarlas. La comparación coherente
  WAIT/EXPLORE normaliza el orden científico, integra WaitRegret por capacidad ociosa, conserva la
  escalera protegida y puede solicitar un checkpoint Lightning cooperativo antes de un probe útil.
  ExplorationEvaluations persistidas muestran P(fit), hazard, rollback, valor informativo, espera y
  motivo exacto sin spam. Runs podadas con perfil completo siguen siendo evidencia de recursos.
- Sustituido el cold start GPU dependiente de Runs terminales por Adaptive Resource Intelligence
  v2. Memoria PID/NVML, picos del allocator, trayectorias de fase/progreso y checkpoints activos
  alimentan un modelo de residual futuro compartido entre GPU compatibles. El planner existente
  distingue admisión segura y exploratoria por valor esperado, avanza 1→2→3 de uno en uno, conserva
  un carril protegido y persiste transiciones de recursos sin spam. Reservas grandes pueden probar
  preguntas de recursos distintas y no redundantes en paralelo; el throughput vivo detiene una
  escalera cuyo rendimiento agregado ya haya empeorado.
- Añadida evidencia OOM específica del packing y `RESOURCE_RECOVERY` consciente de checkpoints. Una
  OOM sin atribución ya no inventa una cota intrínseca; no se repiten packings dominados, pero un
  fallo heavy+heavy no prohíbe globalmente heavy+small. La distancia respeta dominios lineales,
  logarítmicos, categóricos y condicionales, ampliando incertidumbre fuera del soporte observado.
  La calibración usa underprediction leave-one-out consciente de parámetros, las cotas censuradas
  cercanas ensanchan la cola y snapshots activos atómicos sobreviven solo como conocimiento
  provisional, nunca falsamente vivo o exacto.
- Expuestos los artefactos gestionados ya finalizados de cada Run de Study mediante
  `lf show WORK --run CLAVE` y la pestaña **Artifacts** de la seed. El modelo de lectura compartido
  muestra ruta utilizable preferida, ubicaciones gestionada/publicada, rol, tipo MIME, bytes,
  SHA-256, retención y metadatos sin copiar ni abrir contenido remoto.
- Añadida inteligencia adaptativa de recursos por candidato HPO. Trayectorias físicas/allocator
  acotadas durante toda la Run activa, picos exactos y censurados, duración/tiempo a envolvente, cotas OOM y firmas compatibles
  de Work/código/entorno/hardware alimentan un modelo bootstrap mixed-space persistente reutilizable
  entre Studies compatibles.
- Añadida una capa de placement posterior al ranking científico: compromisos futuros conservadores,
  rechazo duro de reintentos dominados, `RESOURCE_BLOCKED` separado de inviabilidad del dispositivo,
  packing best-fit de varios candidatos, backfill por ventana predicha, reserva anti-starvation e
  interferencia aprendida. Las predicciones se condicionan por dispositivo heterogéneo; una
  frontera totalmente bloqueada obtiene una ampliación científica acotada y la inviabilidad dura
  termina explícitamente en vez de sondear para siempre. Un benchmark CPU sintético compara utilización, trabajo útil/tiempo,
  bloqueo, starvation, desperdicio OOM y errores de predicción frente a una Run fija por GPU.
- Expuesto el modelo de lectura de recursos en Resources del Study: VRAM física libre/externa/LF,
  compromisos actuales/futuros y headroom predicho, intervalo/soporte/calibración del candidato, P(fit), motivo de
  admisión/bloqueo y elección de backfill. El análisis final registra muestreo condicionado por
  recursos sin confundir escasez con evidencia científica negativa.

### Corregido

- El pruning adaptativo de curvas queda desactivado hasta que al menos dos candidatos distintos
  terminados aporten una calibración retrospectiva real del endpoint, incluido un error de curva
  finito. Así las Runs iniciales crean referencias fiables en vez de podarse entre curvas igualmente
  provisionales. La frontera científica GPU en espera queda además acotada respetando Runs activas
  y paralelismo restante, evitando que cada nuevo hash de cola consuma cientos de candidatos bajo el mismo bloqueo
  de recursos.
- La reposición HPO por capacidad física consume candidatos/semillas iniciales aplazados mediante
  la misma selección que las finalizaciones; una GPU libre no espera una cola inicial invisible.
- Las métricas Work con paso publican progreso de recursos acotado, sin permanecer en `startup`
  hasta terminar. Cada hijo adaptativo limita hilos nativos a su cuota CPU en lugar de heredar el
  presupuesto OpenMP del Job completo. No cambian objetivos ni guardas de memoria y no se parchean
  en caliente los workers remotos inmutables existentes.
- Separado `BASELINE_ADMISSION` de cold start de los experimentos reales de recursos 1→2+
  `EXPLORATORY_ADMISSION`. Las baselines llenan primero cada GPU concedida y ociosa sin consumir
  carriles exploratorios; la evidencia viva puede iniciar un probe controlado de co-localización
  antes de que termine una baseline. El refill científico usa identidades exactas en cola/activas
  en vez de una ampliación por evento terminal, y la telemetría explica grants
  solicitados/iniciales/actuales, cada slot admisible y cada GPU ociosa, persistiendo transiciones
  explícitas `GPU_ALLOCATION_SHRUNK`. El JSON Schema de Work acepta ahora los valores de
  concurrencia `auto` ya soportados y documentados.
- Corregida la comparación accidental de objetos de evidencia cuando dos observaciones vivas de
  recursos tenían la misma distancia durante la predicción GPU adaptativa. Los empates de vecinos
  y placement exploratorio usan ahora claves escalares deterministas, evitando que un Study válido
  termine con un `TypeError` de `ActiveResourceEvidence`. Las rutas de fallos y el análisis final
  también se normalizan a JSON estricto para que un `PosixPath` no rompa el cierre; ambas
  condiciones se diagnostican como fallos internos y no como errores de configuración del usuario.
- Sustituidas las transferencias monolíticas de Studies vivos por un índice compacto
  `interactive.json`, lecturas lazy de la Run seleccionada e historial JSONL paginado. Los refresh
  de la Consola conservan scroll de tablas/logs y pan/zoom explícito de gráficas.
- Corregido un hueco event-driven por el que acciones diferidas visibles como en cola no estaban en
  la cola ejecutable y una GPU concedida podía quedar ociosa hasta terminar otra Run. La capacidad
  disponible pide ahora una frontera científica acotada inmediatamente; el planner existente de
  memoria/throughput sigue decidiendo la admisión.
- Corregido pruning falso por usar `early_stopping.min_step` como horizonte de predicción. Solo es
  el umbral mínimo de evidencia; sin frontera de fidelidad declarada se proyecta una ventana local
  observada y una pendiente ruidosa no puede podar a un candidato aún competitivo en el mismo step.
- Añadida reconciliación viva de grants command para centros como CITIUS: `gpu exec` deriva
  automáticamente `gpu env` (o usa `visibility_command`). Si el grant se reduce solo terminan los
  workers verificados de tokens revocados y sus Runs se reencolan desde checkpoint; el resto sigue,
  los tokens restaurados vuelven a ser elegibles y un fallo del probe bloquea nuevas admisiones sin
  inventar ni ampliar propiedad de GPU.
- Hecha jerárquica y acotada la carga de la Consola: Overview realiza una lectura de inventario por
  proveedor directo —o de estados de Jobs activos si no hay inventario—, usa contadores locales de
  datasets y emite proyecciones compactas de
  Job/Study; Work/Studies evitan sondeos ajenos de recursos y datasets; análisis, historial completo
  de acciones y logs se cargan solo en sus pestañas, y la evidencia por epoch sigue siendo por seed.
  El historial de Work/Study UNKNOWN puede eliminarse mediante un olvido local con preview sin
  borrar un proceso o workspace remoto no verificado.

- Evitado que probes de recursos rechazados persistan el centinela no finito `-Infinity` en el JSON
  estricto del Study y tumben el controlador adaptativo después de terminar correctamente una Run.
  El cold start establece ahora una línea base protegida en cada GPU asignada y ociosa
  aunque el overhead inevitable de driver/contexto deje la VRAM libre algo por debajo de la nominal;
  se conservan las cotas conocidas, el dominio de packings fallidos y la co-localización con evidencia.
- La verificación de directorios grandes `{file: ...}` en mirrors ya no depende del locale del
  shell, enumeración, orden de paths o metadata del host gracias a un fingerprint canónico
  versionado. Las nuevas identidades normalizan paths Unicode, conservan directorios vacíos y
  delimitan cada registro tipado; los bundles legacy siguen siendo legibles.
- Desacoplada la evidencia startup de concurrencia GPU/procesos, protegidos los anchors pendientes
  frente al replanning, diferenciada la invalidación de dispatch de la cancelación científica y
  evitada la ejecución duplicada de identidades diferidas. Survival usa ahora la misma geometría
  logarítmica/condicional de `ParameterSpace` que el resto del HPO.
- Evitado que la cadencia de monitorización, el downsampling visual o los cambios de frontera
  fabriquen confianza o borren liveness. Corregida la semántica de tiempo hasta el próximo
  checkpoint y el rollback mixto checkpointable/no checkpointable; las colas raras subporcentuales
  ya no desaparecen por un cuantil fijo.
- Evitado que máximos minúsculos del allocator, una cola a capacidad equiprobable permanente, el
  veto absoluto de `RAMPING` y la duración desconocida ficticia de un segundo mantengan GPU ociosas
  con una Run indefinidamente. Los vecinos ya no imponen cotas provisionales intrínsecas y los draws
  conjuntos no correlacionan Runs por índice; rampas reales, cotas OOM, packings fallidos, máximos de
  Runs y regresiones de throughput continúan bloqueando de forma segura.
- Hecha transaccional la publicación de datasets gestionados entre sistema de ficheros y registro:
  un conflicto conocido de versión inmutable se rechaza antes del commit, un fallo tardío de
  registro elimina solo el directorio creado por ese intento y un registro remoto conflictivo y
  obsoleto solo se puede reconciliar tras demostrar que su ruta registrada no existe. Los
  diagnósticos de réplica usan ahora las opciones reales `--source`/`--destination`, comprueban
  antes los conflictos de destino y explican por qué se rechaza un relay remoto-remoto no
  configurado sin modificar ninguno de los dos lados.
- Eliminado un bloqueo de liveness del controlador de Studies causado por recalcular vecinos
  contrafactuales sobre todo el pool HPO para cada parámetro, pareja y remuestreo. El análisis vivo
  reutiliza geometría/distancias, evalúa un diseño de referencia determinista acotado y rota una
  shortlist científica acotada sin reducir el pool completo elegible para el optimizador. Así se
  recogen Runs acabados/OOM y se rellenan slots sin esperar al análisis descriptivo.
- Hechos seguros los canvas de `textual-plot` bajo `NO_COLOR`; las gráficas nativas ya no cierran
  Textual al aplicar el filtro monocromo a un segmento vacío sin estilo de la dependencia.
- Añadida la acción siempre visible **Delete Study History…** en cada Study. Reutiliza el borrado
  semántico exacto de Work, muestra progreso de preview/aplicación, exige confirmación y no puede
  borrar Runs activos ni otra ejecución homónima.
- Hecha equitativa y work-conserving la planificación GPU adaptativa: el startup Sobol automático
  llena el ancho paralelo seguro con candidatos distintos, los slots globales libres priorizan la
  GPU concedida menos cargada/más ociosa y una OOM reduce solo su dispositivo antes de recuperarse
  gradualmente con evidencia. `gpu_memory` sigue siendo un suelo de seguridad por lanzamiento
  dentro de la envolvente aprendida, nunca una reserva multiplicada por Runs activos.
- Ampliado el editor de clúster de la Consola desde seis campos básicos al perfil durable completo:
  referencias de autenticación, runtime/PyTorch, retención de almacenamiento/SSH, toda la política
  GPU y los mapas OpenSSH/SLURM avanzados validados se conservan sin pérdidas silenciosas. Las
  combinaciones inválidas permanecen en la modal con su error y nunca se persisten.
- Evitado que un Work que pide GPU resuelva silenciosamente un entorno PyTorch CPU cuando falla el
  launcher command del centro. Los Studies adaptativos reducen la concurrencia al grant no vacío
  exacto de `CUDA_VISIBLE_DEVICES` si es menor que el máximo pedido; scheduler sigue siendo exacto y
  nunca se infiere ningún identificador físico.
- Eliminada la amplificación cuadrática al planificar Studies adaptativos: el pool determinista ya
  no se copia dentro de cada especificación candidato/seed, por lo que presupuestos HPO grandes y
  válidos llegan al primer Run con memoria lineal.
- Conservada la cancelación exacta del Study semántico antes de que el worker publique telemetría.
  Los fallos periódicos de proveedor en Study/Seed quedan ahora como estado inline obsoleto/error,
  sin notificaciones repetidas en cada refresco.
- Conservado el snapshot de cada pantalla raíz durante los refresh en segundo plano. El indicador
  de carga solo aparece en la primera lectura, una línea discreta informa de la antigüedad de la
  última actualización correcta y un fallo de refresco mantiene los datos anteriores visibles.
- Hecho que la tabla de estados de Work y su visor acotado de logs se actualicen en vivo sin
  solapar peticiones; un log sin cambios o temporalmente inaccesible conserva la última vista útil.
- Hecha atómica y visible la transición de validar un Work reciente a encolarlo. La representación
  de un plan complejo ya no puede dejar la modal bloqueada antes del envío: corchetes y backticks
  escritos por el autor se muestran como texto literal, y los fallos siguen apareciendo en el
  propio diálogo.
- Evitado que ejecuciones Work homónimas locales y remotas cierren las tablas de Work/Overview por
  clave Textual duplicada. Filas y acciones cancelar/borrar usan ahora el `work_id` semántico
  exacto; el nombre humano queda únicamente como etiqueta.
- Hecho visible el borrado de DatasetVersion desde cualquier pestaña y explícito desde el primer
  clic: espera de preview/aplicación, cancelación, fallo y éxito tienen estado visible, y se bloquean
  activaciones duplicadas mientras trabaja.
- Sustituidas las tres acciones rivales de Run Work por un único Submit protegido. YAML reciente y
  explorado rellenan el mismo selector; Submit siempre valida y explica antes de lanzar, muestra su
  fase y no puede repetirse mientras está activo.
- Eliminada la reserva VRAM oculta por oleada que contaba dos veces `gpu_memory` para Runs activos y
  podía limitar una GPU de 80 GiB a tres entrenos con umbral de 20 GiB aunque hubiese memoria libre.
  La admisión combina ahora el suelo por lanzamiento, la ocupación física y la envolvente futura
  aprendida. Una
  OOM CUDA sigue aislada y reintentable, pero reduce el límite vivo de packing del Study por debajo
  de la concurrencia fallida antes de reencolar, sin alterar los demás Runs.
- Desactivada por defecto la convergencia implícita por racha de récords. Los Studies adaptativos
  consumen el presupuesto de candidatos declarado salvo límite explícito de Runs/tiempo o
  `convergence_patience` positivo opt-in; una cobertura multidimensional escasa ya no se confunde
  con convergencia. FINISH se persiste antes del análisis final con el motivo exacto.
- Conservadas las etiquetas categóricas HPO en las gráficas, eliminadas pseudolíneas engañosas de
  incertidumbre y añadida inspección exacta al pulsar puntos o barras.
- Restablecidos los límites automáticos de datos de cada gráfica de aprendizaje al cambiar de
  página, evitando que el zoom/desplazamiento de otra métrica oculte una escala distinta.
- Hecha disponible la evidencia de parámetros HPO mientras el Study sigue vivo y aún no tiene un
  resultado final de Execution. La Consola usa el análisis vivo acotado, lo refresca, muestra
  confianza numérica y textual y conserva respuesta/soporte/dispersión/interacciones.
- Hecho que el navegador raíz de Studies se refresque en vivo y justo tras el envío conservando la
  selección; sustituido el preview ilimitado de trials/admission que aplastaba la tabla por un
  resumen compacto de objetivo, Runs, líder y admisión.
- Sustituida la salida cruda y duplicada del scanner PyYAML en **Run Work** por un único panel de
  validación con fichero, línea, columna, fragmento acotado, cursor y una indicación correctiva.
- Mantenidas accesibles acciones, pestañas y evidencia al ampliar la consola de actividad mediante
  un viewport superior independiente, con scroll y altura mínima protegida.
- Sustituido el JSON crudo de confirmaciones, notificaciones de acciones y previews modales de Work
  por un renderer semántico acotado compartido.
- Evitada la competencia del bootstrap interactivo con pantallas ocultas o probes de recursos. La
  Consola comparte un factory, serializa operaciones y pausa el sondeo hasta finalizar, igualando la
  ruta fiable del CLI aislado.
- Hecho convergente el borrado completo de DatasetVersion cuando sus bytes se eliminaron a mano:
  limpia registros obsoletos locales/remotos y no deja una versión vacía en el navegador.
- Sustituido `unavailable` en evidencia ausente por pruning por estados explícitos podado/no observado.
- Corregida la navegación de Study fallido cuando el read model acotado contiene `study: null`; tras
  confirmar con una recarga acotada que no se publicó telemetría, el workspace abre la pestaña Logs
  y muestra el diagnóstico de preparación/runtime en vez de bloquear al usuario con un `KeyError`.
- Conservados el panel de Overview enfocado y la entidad estable seleccionada entre refresh
  asíncronos, eliminando el salto de un clúster seleccionado al primer Study.
- Corregida la normalización de CPU personal (porcentaje de proceso dividido entre núcleos del host)
  y comparada GPU en unidades homogéneas: porcentaje VRAM total y personal.
- Evitado que un fallo transitorio del probe de memoria CUDA termine un Study adaptativo. La
  admisión se pausa de forma segura mientras continúan las Runs activas, reintenta la observación,
  conserva la causa acotada y solo falla tras una indisponibilidad persistente sin Runs activas.
- Conservada la identidad terminal de Study y su última telemetría de trials/seeds/HPO al
  reconciliar estados de proveedor más pobres, evitando que un Study fallido pase a Work normal.
- Corregidos en Study Analysis el orden para minimización, la metadata real de validación
  leave-one-candidate-out, los dominios condicionales exactos, la falsa estabilidad con una seed,
  la fiabilidad sensible al surrogate, la cobertura de región observada, la confirmación mediante
  margen de equivalencia y la separación entre eficiencia por Run y gasto total del controlador.
- Corregida la activación de filas y sustituidos los modales genéricos por una pila de navegación
  real. Enter/derecha abre Work, Study, clúster, dataset o resultado y Esc/izquierda retrocede un
  único nivel.

### Añadido

- Añadida una capa unificada de diseño científico al HPO adaptativo. Control live y análisis final
  comparten preguntas estructuradas de parámetros/interacciones, región óptima práctica y un único
  significado auditable de confianza: estabilidad de la conclusión exacta bajo remuestreo por
  candidato y consciente de seeds compartidas.
- Añadida asignación automática entre rendimiento y comprensión. El controlador por eventos
  pondera oportunidad posterior de mejora práctica frente a entropía de preguntas no resueltas por
  coste observado, puede programar `DESIGNED_PROBE` emparejados y vuelve a optimizar si reaparece
  mejora plausible, sin nuevos knobs YAML de fases.
- Añadidas calibración jerárquica del ruido dentro de candidato, comparaciones con seeds compartidas,
  replicación de incumbent/challengers y evidencia persistida de propósito/pregunta/O/K. Un
  benchmark CPU determinista a igual presupuesto protege el regret mientras mide conclusiones
  científicas resueltas.
- Añadido aislamiento automático del proyecto consumidor mediante el `pyproject.toml` más cercano,
  un `[tool.lambdaforge].project_id` estable opcional, `lf project`, namespaces propios para
  controlador/MRU/estado remoto, mirrors de clúster superpuestos recursivamente y acceso filtrado
  seguro a Jobs legados. Perfiles, credenciales y leases GPU/proceso del host siguen compartidos.
- Añadidos ayuda estadística contextual, dashboard visual de Coverage, matriz de interacciones y
  exportaciones Plotly offline explícitas para Study, parámetros, curvas y recursos. Los informes
  ofrecen hover exacto, incertidumbre sombreada real, mapas de calor y superficies 3D sin añadir
  Plotly a las dependencias base.
- Sustituidos bloques crudos de Seeds, Pareto y Findings por tarjetas resumen, tablas separadas de
  trade-offs científicos/recursos y recomendaciones ampliables.
- Añadidos a **Run Work** un explorador filtrado a YAML y una lista reciente acotada alimentada por
  el historial local de Jobs y selecciones MRU persistentes; Enter vuelve a validar y envía
  directamente al clúster seleccionado visible.
- Añadida una consola de actividad de clúster con fases, tiempo transcurrido, tres tamaños,
  separador arrastrable, limpieza y confirmación exacta de aplicación.
- Añadidos resumen lógico exacto de split/target, carga automática acotada de miembros, acciones
  contextuales Stats/Integrity y borrado confirmado de versión completa en Datasets.
- Añadidos conteos numéricos exactos bajo las barras de estados de Runs.
- Añadidos estados explícitos de carga remota y error de recuperación en Study y Seed, además de
  migas de pan pulsables que usan la pila real de navegación.
- Reconstruido el Overview del Study con tarjetas semánticas de estado/trials/líder/cómputo,
  gráficas de objective y estados de Run, y tabla compacta de parámetros líderes. Las marcas de
  trial tienen ahora columna propia.
- Reconstruido HPO alrededor de dominios declarados frente a observados, regiones mejor respaldadas,
  importancia/fiabilidad, gráficas de respuesta e incertidumbre, soporte/dispersión, diagnósticos
  por pares e historial completo Acción/Trial/Motivo con detalle navegable de cada decisión.
- Añadidos nombres humanos automáticos y
  `LightningTrainConfig.epoch_metric_display_names` opcional; las etiquetas nunca alteran la clave
  real ni la evaluación del objective, y la utilidad compuesta interna se presenta como
  «Composite selection score».
- Sustituidas las sparklines artesanales por el widget nativo `textual-plot`, con ticks temporales
  humanos y fijos, líneas CPU/RAM/GPU Braille, clave de color externa y pan/zoom. El dashboard reutilizable aparece en
  Overview, el navegador Clusters y el workspace de cada clúster.
- Migradas las curvas de aprendizaje de Study al mismo widget nativo, conservando páginas de cuatro
  métricas y añadiendo ejes automáticos, navegación interactiva y marcadores verde-óptimo/
  rojo-seleccionado. Un entorno editable antiguo muestra un aviso de reinstalación en vez de
  conservar un segundo renderer de gráficas.
- Estabilizadas las gráficas de clúster en un eje fijo de cinco minutos `5m`→`now` y movida la clave
  total/personal fuera del área de datos. Añadidos controles de página aptos para ratón, tablas de
  épocas horizontalmente desplazables con todas las métricas y Back contextual en cada workspace.
- Aplanado el estilo de Exit para que el foco no dibuje un bloque de variante dentro del botón.
- Separados los controles Action/Browse/Session, compactados los botones contextuales y añadidas
  tarjetas resumen y detalle semántico acotado para Clusters y Datasets en lugar de JSON crudo.
- Reutilizado en Clusters el último snapshot de recursos de Overview, evitando otra tanda de probes
  remotos solo para dibujar los mismos datos de raíz.
- Reconstruido Overview de la Consola como tres paneles separados para Clusters, Work y Studies,
  con progreso conciso, resúmenes formateados, historial vivo CPU/RAM/GPU, contexto honesto del
  uso personal y un control Exit visible permanentemente. Los refresh no se solapan, evitando que
  un clúster lento provoque conexiones de proveedor duplicadas.
- Añadido el recorrido Study → Trial → Seed → Epoch con curvas vivas acotadas, páginas de cuatro
  métricas, objetivos current/best/final/selection, marcas de pruning censurado, GPU/recursos, logs
  aislados e inspección exacta de todos los escalares de una época.
- Añadidas vistas navegables de análisis para resumen, asociaciones por parámetro, interacciones,
  cobertura observada, incertidumbre empírica/modelada de seeds, Pareto científico/de recursos y
  findings. TUI e informe HTML consumen el mismo `analysis.json` versionado.
- Añadidas operaciones directas mediante servicios para Work, clústeres, datasets y resultados,
  con preview exacto y confirmación destructiva. La paleta solo anuncia acciones con handler real;
  el inventario etiqueta explícitamente como solo-CLI las restantes.

### Interno

- Se conserva temporalmente el módulo inaccesible `LiveJobMonitor` como oráculo de regresión para
  telemetría/renderizado acotados mientras se migran operaciones avanzadas solo-CLI. No se restaura
  la ruta pública `lf top`; borrarlo antes de paridad real eliminaría comportamiento probado.

## [0.14.0] - 2026-09-01

### Añadido

- Análisis de estudios determinista/versionado con semántica exacta de objective actual, óptimo,
  final y de selección; pruning censurado, incertidumbre bootstrap, comparaciones pareadas y
  screening separado de confirmación.
- Validación del surrogate por candidato, importancia funcional global y de región superior,
  respuestas ajustadas, interacciones/superficies, cobertura marginal/conjunta, bordes, resolución
  del pool, estabilidad, constraints, calidad de pruning y Pareto de recursos.
- Persistencia atómica automática de `analysis.json`, `lf results analyze`, JSON estable e informes
  Plotly offline opcionales mediante `lambdaforge[analysis-report]`.
- Evidencia estructurada de admisión GPU/CPU/RAM para explicar colas, VRAM por dispositivo y espera
  sin convertir presión temporal en fallo científico.
- Consola de investigación Textual 8.2 al ejecutar `lf`, con Overview, Work, Studies, Clusters,
  Datasets y Results, carga asíncrona, datos stale, ayuda contextual, paleta y confirmaciones.

### Cambiado

- Textual es la única arquitectura interactiva; automatización conserva CLI/JSON. Se retiran las
  rutas públicas `lf top`, `lf clusters setup` y `lf clusters modify` para no mantener dos UIs.
- `lf` sin subcomando abre la Consola solo en TTY; con redirección o JSON imprime ayuda y sale.
- Actualizada toda la documentación humana/técnica/de agentes en inglés y español y aclarada la
  naturaleza predictiva/descriptiva, no causal, del análisis posterior.

## [0.13.3] - 2026-09-01

### Corregido

- Corregida la evidencia multi-fidelidad: resultados de seeds se agrupan por rung exacto
  `(candidato, target, maximum)`, un candidato puede generar varias observaciones y nunca se
  reetiqueta una media heterogénea como presupuesto completo.
- Eliminada la semántica residual de compromiso de cola/rondas. Cada evento replantea acciones aún
  no despachadas, registra `CANCEL_QUEUED_ACTION` con coste científico cero y rellena slots libres;
  una promoción espera evidencia comparable ya en vuelo antes de decidir prematuramente.
- Sustituida la falsa «información esperada» por un `controller_value` centralizado, acotado y
  documentado, dividido por coste incremental observado.
- Corregida la utilidad compuesta viva para combinar componentes del mismo step y conservar el
  mejor checkpoint histórico aunque salga del tail acotado.
- Permitido usar una métrica como componente y constraint; añadida agregación entre seeds `mean`,
  `worst` y `lcb` con evidencia ausente/insuficiente fail-closed.
- Centralizado el ajuste de supervivencia y publicados sus coeficientes. Pruning sigue siendo
  evidencia censurada; fallos operacionales y preemption siguen neutrales.
- Separados en `lf top`/JSON los diagnósticos marginales descriptivos del `surrogate_belief` real
  GP/k-NN, conservando el último snapshot ligero sin serializar modelos.
- Corregida la ruta CI del provider opcional y añadidas pruebas BoTorch obligatorias sin skip para
  multi-fidelidad numérica, espacio mixto/condicional, pendientes, ruido, predicción a fidelidad
  objetivo y ajuste de supervivencia.

### Cambiado

- Documentada con precisión la arquitectura como surrogate sensible a fidelidad más scheduler
  externo sensible a coste, junto con rungs exactos, cola provisional, constraints robustas,
  métricas dependientes de threshold y calibración retrospectiva del pruner.
- Ampliadas regresiones end-to-end para runner→observaciones→samplers, sustitución de cola, fallback
  controlado, utilidad compuesta viva, surrogate retenido y falso prune deliberado de late bloomer.

## [0.13.2] - 2026-09-01

### Corregido

- Unificado HPO adaptativo alrededor de una única utilidad científica alineada por checkpoint. El
  objetivo puede ser escalar o compuesto con rangos fijos y agregación ponderada/geométrica/
  Chebyshev; las constraints siguen separadas y nunca se mezclan componentes de épocas distintas.
- Rehecho el pruning a nivel de candidato usando seeds activas e históricas, incumbents terminados,
  incertidumbre conservadora, calibración retrospectiva, umbrales separados y confirmación inmune.
- Sustituida la penalización fija de censura por un modelo conjunto de supervivencia con intervalos;
  pruning aporta evidencia censurada, pero recursos, infraestructura y preemption son neutrales.
- Eliminadas barreras de ronda/startup: cada Run terminal puede elegir `START_NEW`, `ADD_SEED` o
  `PROMOTE_FIDELITY` por información esperada/coste, evitando seeds duplicadas y auditando alternativas.
- Añadida preemption conservadora y segura por checkpoint para Runs de fidelidad ya puntuados. Un
  suelo de 30 segundos, histéresis del 50 %, protección de confirmación/startup y parada cooperativa
  evitan thrashing; `PREEMPT`, `PAUSE`, `CONTINUE` y `RESUME_PREEMPTED` quedan auditados y neutrales.
- Separados presupuesto ejecutado `trials` y `proposal_pool_size`, incorporada fidelidad al modelo,
  rechazados knobs raíz ambiguos/no-op y añadidos terminaciones, confirmación incompleta y costes.
- Ampliados `lf top`/overview con componentes, Pareto diagnóstico, incertidumbre de poda por
  candidato, slots/acciones del scheduler y la probabilidad/referencia exactas que justificaron
  cada poda. Añadidos informes retrospectivos con ahorro simulado, falsos prunes, regret y
  calibración probabilística/de curva.
- Hecha útil la evidencia HPO temprana: respuesta marginal y cobertura por pares se muestran desde
  dos candidatos comparables, la ganancia predictiva empieza con tres manteniendo confianza baja y
  un `lf top` nuevo reconstruye localmente análisis remotos antiguos. Los Runs podados aportan tasas
  visibles por región y evitación suave de vecindad censurada sin fingir objetivos completos.
- Eliminados los contextos CUDA persistentes por GPU del probe del controlador HPO. La VRAM libre
  se observa en un hijo efímero que hereda el grant, por lo que monitorizar no ocupa una plaza
  científica ni retiene memoria que impida admitir el último Run de `runs_per_gpu`.
- Un Trial con todas sus seeds podadas queda ahora terminal `pruned`, no `failed`; sus curvas
  parciales se conservan como evidencia censurada sin contaminar estadísticas de objetivos
  completos, y streams métricos duplicados ya no mezclan objective actual y óptimo terminal.
- Reservadas al menos tres filas de seed con alturas comunes de terminal acotando previews de
  parámetros/métricas; el detalle completo queda a un nivel de navegación.
- Separada la evidencia actual y óptima en todo estudio adaptativo. HPO terminado clasifica ahora
  la media del mejor checkpoint de cada seed mientras las curvas actuales al mismo step siguen
  decidiendo pruning; `lf top` muestra ambos valores y la seed/época ganadora sin mezclarlos.
- Aclarado que Direct/SLURM decide cómo lanzar procesos, no el tipo de GPU, y permitida salida
  limpia desde cada pregunta del asistente mediante `0`, `q`, `quit` o `exit`.
- Hechos pickle-safe los metadatos inmutables de resultados/artefactos al cruzar workers spawn. Un
  Run completado con artefactos ya no puede fallar después con `cannot pickle 'mappingproxy'`; esa
  firma se clasifica además como fallo interno y no como configuración del usuario.
- Los estudios terminales sin índice de telemetría caen ahora a Attempts numerados y logs normales
  en `lf top`, conservando el fallo real en vez de una pantalla de datos no disponibles.
- Aislado cada Run adaptativo CPU/GPU en su propio worker: un proceso matado ya no rompe un pool
  compartido ni aborta entrenos ajenos. Workers perdidos y OOM CUDA tienen reintento acotado con
  checkpoints; si el fallo se repite queda como evidencia terminal mientras los demás continúan.
- Sustituida la comprobación fatal global `runs_per_gpu × gpu_memory` por admisión dinámica por
  Run. Las GPU temporalmente ocupadas esperan y se sondean, las disponibles continúan a capacidad
  parcial, los lanzamientos en el mismo dispositivo se escalonan y solo falla como configuración un
  umbral físicamente imposible en todas las GPU asignadas.
- Evitado el deadlock tras terminar un Run GPU: cada Run empaquetado usa ahora un proceso nuevo de
  un worker que termina con resultado o error y libera su contexto CUDA, en vez de dejar pools
  ociosos reteniendo VRAM mientras la cola espera indefinidamente.
- Evitada la carrera entre el refresco del estudio y el cierre del worker que podía devolver un Run
  terminal a `running`: las observaciones de mejor época del controlador tienen ahora un registro
  atómico separado, por lo que los contadores finales y la admisión no quedan bloqueados.
- Corregidos `lf help`, ayuda anidada en forma natural y `--help` convencional para terminar con
  éxito, también cuando otra aplicación llama directamente al entry point.

### Añadido

- Guardas de resultado explícitas mediante `objective.constraints`: se evalúan en la mejor época
  del objetivo primario y se promedian entre seeds; evidencia ausente/incumplida hace al candidato
  no factible y lo excluye del ajuste/selección sin ocultar su registro.
- Relleno de adquisición asíncrono acotado: uno o dos candidatos de anticipación del posterior
  actualizado pueden ocupar recursos antes de terminar un lote lento, qLogNEI condiciona en todos
  los pendientes y cada decisión queda auditada sin cancelación especulativa masiva.
- Detalle visual por hiperparámetro en `lf top` con curvas de respuesta, barras categóricas y tabla
  de calor de ganancia predictiva conjunta. Puntos y matriz acotados también aparecen en JSON con
  semántica explícitamente no causal.
- Añadida una consola de evidencia HPO con `i` en estudios adaptativos de `lf top`. Explica por
  parámetro dirección/posible umbral numérico o contraste categórico con cobertura, efecto,
  confianza conservadora, sugerencia de siguiente evidencia y última acción real del controlador.
  El mismo modelo acotado y explícitamente no causal está disponible en el JSON de overview.
- Toda `search` con objective activa ahora por defecto la política adaptativa completa: inicio Sobol
  scrambled, adquisición mixta dependiente de resultados, asignación probabilística de seeds
  compartidas, pruning conservador, límites de convergencia y confirmación con seeds nuevas.
  BoTorch qLogNEI mixto y sensible al ruido sigue opcional y aislado, con fallback k-NN determinista.
- Añadida promoción acumulativa explícita `search.fidelity` mediante `self.fidelity` y checkpoints
  gestionados; Lightning reanuda automáticamente presupuestos crecientes de epochs y la
  confirmación final usa fidelidad completa.
- Añadida evidencia compacta de replay/auditoría en `hpo-control/state.json` y el diario append-only
  `decisions.jsonl`, con backend/fallback, `START_NEW`, `ADD_SEED`, `RESUME`, parada y confirmación.
  Los resúmenes enlazan estos registros e informan incertidumbre/fidelidad.
- `strategy: exhaustive` es ahora un contrato de sweep exacto para `values` finitos y ramas `when`;
  se rechazan rangos continuos y límites de candidatos en vez de muestrearlos silenciosamente.
- Evidencia ampliable para Runs fallidos en `lf top`: `e` alterna el traceback persistido tanto en
  paneles de seed como en logs de Attempts, incluida fase y ruta exacta del resultado.
- Propuesta secuencial dependiente de resultados: un conjunto inicial que cubre el espacio precede
  lotes de adquisición k-NN numérica/categórica, y `lf top` solo publica parámetros al proponer
  realmente el Trial en vez de presentar todo el pool determinista como ya decidido.
- Procedencia de índice/token GPU por seed en resultados, detalle JSON y `lf top`.
- Sustituidos los sparklines de recursos/estudios de `lf top` por series temporales Unicode
  enmarcadas de alta resolución inspiradas en nvtop, sin dependencia nueva de plotting.
- Desplazamiento horizontal de logs largos y selección de curvas Lightning mediante
  `epoch_chart_include`/`epoch_chart_exclude`.
- Color semántico con soporte `NO_COLOR`, historiales compactos de clúster, parámetros completos del
  Trial seleccionado, páginas de cuatro curvas, tabla de épocas seleccionable, marcador en las
  curvas, detalle escalar por época y selector explícito de salida bruta.
- Simplificadas las tablas de estudio eliminando resúmenes truncados redundantes, añadiendo un panel
  completo de métricas de la seed seleccionada y usando `n`/`p` para páginas de curvas.
- Navegación de estudio consciente del objective: Trials nombran métrica/dirección, las seeds
  separan época última y óptima, y tablas/gráficas conservan marcador verde de óptimo junto al rojo
  seleccionado incluso tras reducir curvas.
- `lf clusters setup` y `lf clusters modify` como flujos de terminal explicados y ligeros sobre los
  comandos nativos existentes; cubren credenciales, rutas, runtimes, storage, scheduler y GPU sin
  duplicar el backend de configuración.
- Navegación con flechas/Enter y explicación enfocada de consecuencias/riesgos en las opciones del
  setup, manteniendo fallback numerado igual de documentado y salida segura en cada pregunta.
- Claim/release GPU argv atómicos por clúster. Se prefieren wrappers autocontenidos como CITIUS
  `gpu exec`; un claim persistente se libera tras éxito, fallo, cancelación o submit fallido y se
  rechaza con SLURM.

### Cambiado

- Las propuestas bayesianas usan ahora mejora esperada conjunta con ruido, error estándar entre
  seeds y miembros pendientes del lote. La confianza del panel HPO exige tamaños de muestra
  conservadores, separa explicación marginal de decisión conjunta e informa podas censuradas. El
  pruning requiere por defecto dos steps comunes desfavorables distintos.
- La telemetría distingue el pico de tensores CUDA vivos de la caché actual/máxima del allocator,
  prioriza tiempos de época/validación y libera caché CUDA no usada entre Runs empaquetados. La
  admisión HPO sigue usando memoria por Run explícita y memoria libre del driver, no la caché
  reservada observada.
- Los Runs activos muestran duración viva y tiempos medidos según llegan, usando una estimación
  media por época claramente etiquetada solo mientras no exista telemetría explícita.
- En command/scheduler, `CUDA_VISIBLE_DEVICES` heredado se trata como grants opacos del centro
  (incluidos UUID/MIG), solo se estrecha por hijo y se falla cerrado en vez de inventar o ampliar
  una asignación ausente/insuficiente. Los probes CUDA usan el mismo wrapper del centro.

## [0.13.0] - 2026-08-30

### Añadido

- Observabilidad viva y acotada de estudios: `lf top` avanza de Work a Trials de parámetros y Runs
  de seed con logs aislados autorrefrescados, curvas, resúmenes escalares/de tiempos y fallos.
  `overview --json`, `show WORK --run CLAVE --json` y `logs WORK --run CLAVE` exponen la misma
  lectura sin duplicar checkpoints ni outputs pesados; `LightningRunner` emite automáticamente
  curvas escalares y tiempos de época/validación.
- Modos de acceso GPU por clúster: reserva del scheduler, lease exclusivo directo, host compartido
  deliberado y wrapper de claim del centro expresado como argv.
- `retain_internal=True` para conservar expresamente una segunda copia física publicada,
  `retention.json` con bytes recuperados y `Work.stop_requested` para loops adaptativos propios;
  `LightningRunner` aplica automáticamente el mismo contrato.

### Cambiado

- Las búsquedas con objective y varias seeds son adaptativas por defecto: successive halving asigna
  seeds progresivamente con media/error estándar conservador y early stopping cooperativo por step;
  `strategy: exhaustive` conserva el estudio completo explícito.
- `runs_per_gpu` empaqueta procesos de entreno independientes por cada GPU de la reserva externa,
  exige límite de memoria por Run cuando es mayor que uno y reparte CPU/RAM/storage entre hijos.

### Corregido

- Corregido el cierre de `lf top` al deserializar listas inmutables anidadas del snapshot en segundo
  plano. La intención de estudio se persiste antes del envío, por lo que un Work con `search` o
  varias `seeds` abre el panel de estudio durante la preparación en vez de caer en el log
  del Attempt ordinario.
- Se deja de tratar como entreno cualquier Work con un fichero de telemetría o varios Runs de
  workflow. Solo búsquedas/seeds repetidas publican el índice de estudio; preprocesado, composición
  y Works con map abren coherentemente su log de Attempt normal desde la vista principal.
- La cancelación de Work pasa a ser jerárquica en vez de afectar solo al Job primario: intenta cada
  Job activo, el supervisor directo termina y verifica grupo más workers reparentados/con sesión
  nueva mediante la identidad heredada exacta, y la salida normal recoge hijos supervivientes.
- Los Jobs terminales ya no acumulan outputs gestionados parciales ni duplicados pesados:
  Attempts fallidos/interrumpidos compactan artefactos conservando evidencia ligera, y una copia
  interna publicada solo se elimina tras verificar hash y tamaño del destino; `lf clean` aplica la
  misma política, con vista previa, a Jobs históricos conservados.
- Los entornos gestionados sustituidos se podan después de bootstrap y de preparación automática,
  protegiendo el entorno activo y todas las referencias de Jobs vivos.

## [0.12.1] - 2026-08-25

### Añadido

- `project_root` remoto configurable mediante `clusters add --project-root` o `clusters set`, con
  comprobación en `doctor` y documentación de snapshots pequeños, mirrors compartidos y datasets.
- Progreso por fases y latidos periódicos en bootstrap humano, y refresco automático que conserva
  el scroll en los logs de Attempts de `lf top`; JSON máquina permanece limpio.

- `ManagedFile`, `Work.cache.file/fetch/rate_limit`, checkpoint files y
  `outputs.file/directory` con validación, huella y promoción atómica.
- Reanudación selectiva de `Work.map` mediante dependencias lógicas, keys por campo, validador y
  retries/backoff por elemento.
- `Work.tools.require/run` con argv sin shell, logs vivos acotados, control de threads del hijo,
  probes de versión y procedencia única en `environment.json`.
- Familia opcional `lambdaforge.clustering` con KMeans, MiniBatchKMeans, DBSCAN, HDBSCAN,
  Agglomerative, `ClusteringResult`, compatibilidad Distance explícita, guard O(N²) y métricas de
  evidencia.
- Manual y política de seguridad completos en español, sincronizados con README y guía de agentes.
- `lf jobs clear [--apply]` y borrado individual definitivo de Job, incluyendo workspace, eventos y
  registro detached exactos.
- `Work.cache.put/get` para bytes, texto y JSON estricto con escritura atómica, sin rutas ni pickle.
- `publish_to`/`overwrite` opcional en outputs gestionados: el artefacto verificado sigue siendo la
  autoridad y se publica además una copia atómica local o del host remoto; se rechazan enlaces
  simbólicos, cambios de tipo y sustituir el propio directorio o uno que lo contiene.
- `attempt_history` en la vista máquina de Work para compartir Attempts numerados con TUI y wrappers.
- Dependencias nativas opcionales declaradas por proyecto: solve Conda exacto con micromamba
  verificado, identidad por plataforma/inventario, prefijo único inmutable, procedencia de
  ejecutables, `bootstrap --project` explicable y locks/cache offline SHA-256 sin afectar pip-only.

### Cambiado

- `lf run` local usa el mismo handoff durable y asíncrono que remoto; `lf top` navega con flechas
  adelante/atrás, usa `d` para borrar una selección terminal y `D` para limpiar historial terminal;
  `Work.log` emite mensajes con fecha y flush.
- Work cache es una categoría real de `lf clean`, coordinada con una lease del Work activo.
- Paths, fingerprints y escrituras atómicas se consolidan; dataset cache y Work cache usan
  directamente `CrossProcessFileLock`.
- `Work.map` queda como concurrencia ordenada sin persistencia oculta; `resume_map` expresa
  checkpoints por elemento y las llamadas antiguas con `key` siguen siendo compatibles.
- `lf top` navega de Work a Attempts numerados y logs sin mostrar IDs largos; `lf jobs` y
  `overview --json` conservan los identificadores para diagnóstico y automatización.
- El manual descubre el catálogo neuronal ya existente en vez de duplicarlo con aliases MLP/GNN o
  una factory adicional.
- La `storage.cache_root` configurada se propaga a procesos Work directos y planificados para que
  cache simple y de ficheros usen realmente la ubicación reutilizable/limpiable elegida.

### Corregido

- Las publicaciones `publish_to` relativas ya no terminan en workspaces de Job con hash: conservan
  el layout del YAML en local y en el mirror remoto persistente. Entradas tipadas mayores que el
  bundle pueden usar ese mirror, pero antes del scheduler deben coincidir exactamente en tipo,
  bytes y SHA-256; contenido ausente, viejo, parcial o con symlinks no ejecuta código científico.
- Las transferencias HTTP chunked/gzip truncadas, incluido `IncompleteRead`, se reintentan desde un
  temporal privado limpio en cada intento limitado; los HTTP permanentes fallan pronto y nunca se
  publican bytes o registros parciales.
- Los logs remotos, `show` y `lf top` recuperan el fallo científico estructurado persistido incluso
  con `--tail`; JSON/debug conserva la evidencia y evita duplicar un traceback ya visible.

- Se recupera el subdir de paquetes nativos instalados desde los registros regulares `conda-meta`
  cuando micromamba 2.8 lo omite en `list --json`, manteniendo verificación exacta de versión,
  build, canal y subdir antes de publicar, después de pip y al reutilizar. Los fallos muestran ahora
  un diff acotado por campos en vez del prefijo completo.
- Los nombres de paquete como `libssh2` ya no se confunden con fallos del transporte SSH; los errores
  tipados de preparación nativa tienen prioridad y se clasifican como entorno.
- El supervisor SSH ya no copia un workspace staged sobre sí mismo y crea stdout/stderr antes de
  lanzar el cálculo; logs antiguos sin stream muestran la causa durable.
- Los Jobs locales ya no pasan a `unknown` por resolver storage relativo desde distintos
  directorios: los nuevos guardan raíces absolutas y los antiguos se recuperan desde su YAML fuente.

### Eliminado

- La subclase vacía `CacheFileLock`; el lock común es la única implementación.

## [0.12.0] - 2026-08-23

`lambdaforge.Work` y `Work.run()` pasan a ser el único contrato ejecutable. YAML queda reducido a
parámetros normales, entradas tipadas, secuencia/paralelismo, seeds y search; se añaden resultados
Execution/Run/Attempt, logs, métricas, outputs, datasets, fingerprints, retry/resume y Workspaces
remotos propios. Se eliminan runners, Tasks y campos de compatibilidad anteriores.

## [0.11.0] - 2026-08-22

Introdujo authoring function-first, marcadores file/dataset, runtime global, búsqueda simple,
operaciones semánticas `show/delete/clean` y publicación streaming, como paso previo al contrato Work
único. Se reforzó ownership de artefactos y borrado exacto.

## [0.10.1] - 2026-08-21

Añadió reconciliación segura de placement de datasets, estados físicos explícitos, discovery
acotado y eliminación idempotente verificada contra manifest e identidad.

## [0.10.0] - 2026-08-21

Consolidó la UX de investigación alrededor de revisiones, Runs y una vista semántica de Work en
overview/top, con agrupación y comparación de resultados.

## [0.9.2] - 2026-08-21

Persistió eventos detallados del ciclo de vida de Jobs y progreso de workflows/preprocessing;
mejoró logs y diagnóstico de preparación frente a progreso científico.

## [0.9.1] - 2026-08-20

Hizo `lf top` responsivo frente a proveedores lentos, limpió entornos superseded tras bootstrap y
centralizó la versión de release.

## [0.9.0] - 2026-08-20

Introdujo envío remoto asíncrono durable y el primer `lf top` interactivo con recursos de clúster,
Jobs seleccionables y estado observable por comandos máquina.

## [0.8.1] - 2026-08-17

Corrigió el lanzamiento remoto para usar el Python exacto del entorno gestionado y no interpretar
incorrectamente `-m` mediante implementaciones antiguas de `env`.

## [0.8.0] - 2026-08-15

Unificó diagnósticos, categorías, códigos de salida, JSON/debug y registros locales redactados para
fallos de configuración, entorno, ejecución, datos, recursos y seguridad.

## [0.7.2] - 2026-08-14

Añadió resolución `auto/existing/managed` de Python remoto, reutilización Conda y fallback
micromamba verificado en espacio de usuario para clústeres con Python antiguo.

## [0.7.1] - 2026-08-14

Corrigió bootstrap desde instalaciones editables o wheel sin buscar `pyproject.toml` dentro del
venv consumidor y consolidó documentación y tests de comportamiento.

## [0.7.0] - 2026-08-14

Incorporó lifecycle completo de datasets: recetas por etapas, índices JSONL, miembros/assets
genéricos, contenido inmutable, placements, materialización, verificación y CLI de inspección.

## [0.6.0] - 2026-08-13

Añadió acciones post-run, control de Jobs directo/SLURM, recursos, logs durables, monitorización,
cancelación segura y multiplexación SSH con fronteras Transport/Scheduler.

## [0.5.3] - 2026-08-13

Implementó selección de PyTorch/CUDA a partir de Python, driver y compute capability reales y
políticas `pytorch.channel/require_cuda`, sin modificar drivers ni toolkit del sistema.

## [0.5.2] - 2026-08-12

Introdujo catálogos de clúster por capas, credenciales password seguras mediante prompt/keyring/env
y personalización por clúster de scheduler, storage y bootstrap.

## [0.5.1] - 2026-08-11

Estabilizó preprocessing real con modos secuencial/I/O/CPU/GPU, aliases de configuración,
validación de outputs y runtime multi-clúster más completo.

## [0.5.0] - 2026-08-11

Añadió configuración amigable compilada a contratos estrictos, TaskContext, inputs/outputs con
nombre, control plane multi-clúster y una CLI más sencilla para principiantes.

## [0.4.1] - 2026-08-10

Endureció HPO adaptativo con surrogate mixto multi-fidelity, curvas bayesianas, incertidumbre de
seeds, memoria explícita y decisiones de pruning/admisión auditables.

## [0.4.0] - 2026-08-09

Introdujo HPO adaptativo asíncrono con Sobol, BoTorch opcional, continuation por checkpoints,
pruning conservador y scheduling consciente de coste/memoria/GPU.

## [0.3.0] - 2026-08-09

Añadió tareas genéricas, preprocessing componible/reanudable, cache, artefactos y tracking de
datasets, además de extensiones de resultados y componentes científicos.

## [0.2.0] - 2026-07-22

Amplió modelos, losses, métricas, componentes graph/vision/sequence/tabular/tree/generative, esquema
de experimentos, migraciones, seeds/grids/ablations, resultados y documentación de agentes.

## [0.1.0] - 2026-07-16

Versión inicial de infraestructura POO para entrenamiento PyTorch reproducible y experimentos YAML.

### Publicación de Python administrado e inventarios de datasets

- Los paquetes Conda resueltos se instalan en el prefijo permanente y se verifican
  antes de publicar recibos. No se mueve un prefijo con rutas absolutas parcheadas;
  la identidad de layout v2 mantiene separados los runtimes antiguos dañados.
- El inventario remoto lee metadatos acotados con la biblioteca estándar del Python
  de arranque, sin depender del entorno científico activo. Usa el validador nativo;
  un error de acceso o corrupción nunca se interpreta como ausencia.
- La semántica de métricas admite nombres explícitos de particiones de datasets,
  además de train/validation/test; la definición de cálculo es independiente del
  conjunto donde se evalúa.

- Consultar manifiestos y muestras de datasets ya no depende de que funcione el
  entorno gestionado de entrenamiento del destino. La lectura acotada con biblioteca
  estándar conserva validación y paginación nativas, sin wrappers GPU ni instalaciones.
