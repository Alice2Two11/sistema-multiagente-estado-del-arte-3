from __future__ import annotations

# Importa herramientas básicas para estructuras de datos, fechas,
# manejo de JSON, rutas de archivos y definición de tipos.
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable
# Importa las estructuras estándar de entrada del agente
# y las referencias a los archivos que utiliza.
from src.contracts.agent_input import AgentInput, ArtifactReference
# Importa las estructuras usadas para devolver el resultado de la etapa,
# incluyendo calidad, advertencias, transiciones y uso de herramientas.
from src.contracts.agent_result import (
    AgentResult, AgentWarning, DecisionInfo, ExecutionStatus, QualityStatus,
    RequestedTransition, ToolUsage, TransitionAction, WarningSeverity,
)
# Importa funciones para crear huellas de la ejecución
# y comprobar si los archivos utilizados cambiaron.
from src.state.fingerprints import build_stage_fingerprints, sha256_file
# Importa la configuración y versiones utilizadas
# por la extracción cuantitativa.
from src.config.quantitative_extraction_policy_config import (
    STAGE_NAME, QUANT_PROMPT_VERSION, QUANT_SCHEMA_VERSION,
    QUANT_FLATTENING_VERSION, ARTIFACT_FILENAMES, validate_quantitative_policy,
)

# Importa las funciones que validan las entradas
# y evitan usar accidentalmente el Ground Truth.
from src.tools.quantitative_extraction.input_validation import load_and_validate_inputs, reject_ground_truth_payload
# Importa la función que extrae los datos cuantitativos de los papers.
from src.tools.quantitative_extraction.extraction import extract_quantitative_records
# Importa la función que organiza los resultados extraídos
# en una estructura más fácil de guardar y analizar.
from src.tools.quantitative_extraction.normalization import flatten_results
# Importa la función que comprueba que los valores numéricos extraídos
# estén respaldados por la evidencia del paper.
from src.tools.quantitative_extraction.evidence_verification import verify_quantitative_rows
# Importa las funciones que calculan la calidad
# de la extracción cuantitativa.
from src.tools.quantitative_extraction.quality import calculate_diagnostic_metrics, diagnostic_quality_status
# Importa la función que guarda los archivos
# generados por la extracción cuantitativa.
from src.tools.quantitative_extraction.artifacts import write_quantitative_artifacts



# Define las herramientas que necesita el 03B para trabajar:
# el LLM, la creación de mensajes y el parser de respuestas JSON.
@dataclass(frozen=True)
class QuantitativeExtractionDependencies:
    llm: Any
    human_message_factory: Callable[..., Any]
    json_parser: Callable[[str], Any]

# Crea una huella de la ejecución del 03B usando el experimento,
# la configuración, las versiones y las dependencias utilizadas.
def build_quantitative_composite_fingerprint(agent_input: AgentInput, policy):
    return build_stage_fingerprints(
        input_data={"experiment_id": agent_input.experiment_id, "run_id": agent_input.run_id},
        config_data={
            "policy": policy,
            "model": agent_input.agent_context.runtime_resources.get("model"),
            "prompt_version": QUANT_PROMPT_VERSION,
            "schema_version": QUANT_SCHEMA_VERSION,
            "flattening_version": QUANT_FLATTENING_VERSION,
        },
        dependencies_data={k: v.to_dict() for k, v in agent_input.dependencies.items()},
    )


# Lee un archivo JSONL y convierte cada línea
# en un registro de Python dentro de una lista.
def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records



class QuantitativeExtractionCapability:
    def __init__(self, dependencies: QuantitativeExtractionDependencies):
        self.dependencies = dependencies

    # Inicia la ejecución del 03B, valida que la entrada sea correcta,
    # carga los datos necesarios y prepara las huellas y archivos de salida.
    def execute(self, agent_input: AgentInput) -> AgentResult:
        started = datetime.now(timezone.utc).isoformat()
        try:
            if agent_input.stage_name != STAGE_NAME:
                raise ValueError("INVALID_CONFIGURATION: stage_name")
            if agent_input.attempt_number != 1: #intento 1
                raise ValueError("INVALID_CONFIGURATION: 03B solo admite attempt_number=1")
            reject_ground_truth_payload(agent_input.to_dict()) #comprueba que no se haya metido el Ground Truth
            policy = validate_quantitative_policy(agent_input.policy) #valida la política de extracción cuantitativa;
            # Carga y valida las entradas que necesita el 03B, incluyendo los datos del corpus y los chunks disponibles.
            df, chunks, _source_manifest = load_and_validate_inputs(
                experiment_id=agent_input.experiment_id,
                run_id=agent_input.run_id,
                dependencies=agent_input.dependencies,
                policy=policy,
            )
            # Prepara la carpeta de salida, calcula la huella de esta ejecución y define dónde se guardará el manifiesto del 03B.
            output_dir = Path(agent_input.agent_context.output_directory)
            fingerprints = build_quantitative_composite_fingerprint(agent_input, policy)
            manifest_path = output_dir / "quantitative_extraction_manifest.json"

            # Comprueba si puede reutilizar resultados anteriores del 03B en lugar de volver a ejecutar toda la extracción.
            if not policy["force_rebuild"] and not policy["deterministic_flattening_repair"] and manifest_path.is_file():
                old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                existing = {name: output_dir / name for name in ARTIFACT_FILENAMES}
                # Si la huella no cambió y todos los archivos siguen existiendo, reutiliza los resultados anteriores y avanza sin ejecutar otra vez el 03B.
                if old_manifest.get("fingerprint") == fingerprints.composite and all(path.is_file() for path in existing.values()):
                    return AgentResult(
                        execution_status=ExecutionStatus.COMPLETED, #Indica que la etapa terminó correctamente.
                        quality_status=QualityStatus.APPROVED_WITH_WARNINGS, #Indica que el resultado se acepta, pero queda una advertencia informativa.
                        #Registra la decisión tomada: no se volvió a ejecutar el 03B porque los resultados anteriores siguen siendo válidos.
                        decision=DecisionInfo(code="QUANTITATIVE_EXTRACTION_REUSED", rationale="Se reutilizaron los nueve artefactos porque el fingerprint no cambió."),
                        #Recupera las métricas de calidad de la ejecución anterior.
                        quality_metrics=old_manifest.get("metrics", {}),
                        #Añade una advertencia informativa indicando que los archivos fueron reutilizados. No bloquea el pipeline.
                        warnings=(AgentWarning(code="REUSED_BY_FINGERPRINT", severity=WarningSeverity.INFO, blocking=False, message="Artefactos 03B reutilizados."),),
                        failure_reason_codes=(),
                        #Solicita al orquestador avanzar a la siguiente etapa sin necesidad de revisión humana.
                        requested_transition=RequestedTransition(action=TransitionAction.ADVANCE, target_stage=None, reason_code="QUANTITATIVE_EXTRACTION_REUSED", requires_human_confirmation=False),
                        #Registra los archivos reutilizados junto con su ruta y su hash para mantener trazabilidad.
                        output_artifacts={name: ArtifactReference(path=str(path), hash=sha256_file(path)) for name, path in existing.items()},
                        tool_usage=ToolUsage(), attempt_number=1, started_at=started,
                        completed_at=datetime.now(timezone.utc).isoformat(), error=None,
                    )

            preserve_sources = bool(policy["deterministic_flattening_repair"])
            # Si debe conservar las fuentes originales, carga los archivos estructurados
            # ya existentes y prepara sus datos para repararlos sin volver a extraerlos.
            if preserve_sources:
                structured_path = output_dir / ARTIFACT_FILENAMES[0]
                raw_path = output_dir / ARTIFACT_FILENAMES[1]
                if not structured_path.is_file() or not raw_path.is_file():
                    raise FileNotFoundError("DEPENDENCY_NOT_FOUND: faltan JSON estructurados para reparación determinista")
                before_hashes = {structured_path.name: sha256_file(structured_path), raw_path.name: sha256_file(raw_path)}
                results = json.loads(structured_path.read_text(encoding="utf-8"))
                raw = _read_jsonl(raw_path)
                errors = []
                calls = 0
            # Si no se pueden conservar los resultados anteriores,
            # ejecuta una nueva extracción cuantitativa usando el LLM.    
            else:
                before_hashes = {}
                results, raw, errors, calls = extract_quantitative_records(
                    df,
                    llm=self.dependencies.llm,
                    human_message_factory=self.dependencies.human_message_factory,
                    json_parser=self.dependencies.json_parser,
                )

            # Organiza los resultados extraídos y luego verifica que los datos cuantitativos
            # estén respaldados por la evidencia disponible en los papers.
            flattened = flatten_results(results) # Convierte los resultados del LLM a una estructura más ordenada y uniforme.
            errors = list(errors) + list(flattened.issues) #Suma a la lista de errores los problemas encontrados durante esa organización.
            kb_rows = {str(row["source_filename"]): row for _, row in df.iterrows()} #Crea un diccionario donde cada paper se puede buscar rápidamente por su nombre de archivo.
            quantitative = verify_quantitative_rows( #Empieza la verificación de los datos numéricos extraídos.
                flattened.quantitative, #Le pasa los resultados cuantitativos ya organizados.
                kb_rows_by_source=kb_rows, #Le pasa la información de cada paper para comparar y verificar los datos.
                chunks=chunks,
                allow_all_clean_chunks_fallback=policy["allow_all_clean_chunks_fallback"],
            )
            #Calcula métricas para evaluar cómo quedó la extracción cuantitativa, usando papers procesados, resultados extraídos y errores encontrados.
            metrics = calculate_diagnostic_metrics(
                papers_processed=len(df), quantitative_rows=quantitative,
                dataset_rows=flattened.datasets, technique_rows=flattened.techniques,
                error_rows=errors, raw_summary=flattened.raw_summary,
                flattened_summary=flattened.flattened_summary,
            )
            # Revisa cómo quedó el 03B, guarda sus resultados
            # y verifica que los archivos originales sigan intactos.
            fallback_used = any(r.get("source_chunk_scope") == "all_clean_chunks_fallback" for r in quantitative) #buscar evidencia en todos los chunks limpios cuando no se encontró suficiente evidencia con la búsqueda normal.
            status_text, reasons = diagnostic_quality_status(metrics, fallback_used=fallback_used, error_count=0 if preserve_sources else len([e for e in errors if e.get("error_type") == "LLM_EXTRACTION_ERROR"]))
            written, manifest = write_quantitative_artifacts(  #guarda los resultados del 03B.
                output_dir=output_dir, results=results, raw_records=raw, errors=errors,
                quantitative_rows=quantitative, dataset_rows=flattened.datasets,
                technique_rows=flattened.techniques, metrics=metrics,
                #Guarda en el manifiesto los datos necesarios para identificar, reproducir y auditar esta ejecución del 03B.
                manifest_base={
                    "stage": STAGE_NAME, "experiment_id": agent_input.experiment_id,
                    "run_id": agent_input.run_id, "fingerprint": fingerprints.composite,
                    "input_dependency": {k: v.to_dict() for k, v in agent_input.dependencies.items()},
                    "policy_status": "PROVISIONAL_DIAGNOSTIC",
                    "flattening_repair_source_hashes": before_hashes,
                },
                preserve_structured_sources=preserve_sources,
            )
            if preserve_sources:
                after_hashes = {name: sha256_file(output_dir / name) for name in ARTIFACT_FILENAMES[:2]}
                if before_hashes != after_hashes:
                    raise RuntimeError("ATOMIC_WRITE_FAILED: los JSON originales fueron modificados")

            # Convierte el resultado de calidad en el formato del sistema, crea las advertencias y registra cómo terminó el 03B.
            quality = QualityStatus(status_text)
            warnings = tuple(AgentWarning(code=r, severity=WarningSeverity.WARNING, blocking=False, message=r) for r in reasons)
            decision_code = "QUANTITATIVE_FLATTENING_REPAIRED" if preserve_sources else "QUANTITATIVE_EXTRACTION_COMPLETED"
            # Devuelve el resultado final del 03B con su calidad, métricas, advertencias, archivos generados y la acción que debe seguir el pipeline.
            return AgentResult(
                execution_status=ExecutionStatus.COMPLETED, quality_status=quality,
                decision=DecisionInfo(code=decision_code, rationale="La capacidad 03B produjo sus nueve artefactos con validación JSON↔tablas."),
                quality_metrics={"technical": {"llm_calls": calls}, "scientific": metrics},
                warnings=warnings, failure_reason_codes=tuple(reasons),
                #si la calidad está aprobada → ADVANCE, si está aprobada con advertencias → ADVANCE, si no cumple → HALT_STAGE
                requested_transition=RequestedTransition(action=TransitionAction.ADVANCE if quality in {QualityStatus.APPROVED, QualityStatus.APPROVED_WITH_WARNINGS} else TransitionAction.HALT_STAGE, target_stage=None, reason_code=decision_code, requires_human_confirmation=False),
                output_artifacts={name: ArtifactReference(path=result.path, hash=result.hash) for name, result in written.items()},
                tool_usage=ToolUsage(llm_calls=calls), attempt_number=1, started_at=started,
                completed_at=datetime.now(timezone.utc).isoformat(), error=None,
            )
        except Exception as exc:
            text = str(exc)
            # Convierte el error en texto y define una lista de errores técnicos, conocidos que el sistema sabe identificar.
            known = (
                "GROUND_TRUTH_POLICY_VIOLATION", "KB_MANIFEST_MISMATCH",
                "DEPENDENCY_HASH_MISMATCH", "DEPENDENCY_NOT_FOUND",
                "INVALID_KB_SCHEMA", "DUPLICATE_KB_SOURCE", "NO_ELIGIBLE_PAPERS",
                "SOURCE_CHUNKS_SCHEMA_INVALID", "INVALID_CONFIGURATION", "ATOMIC_WRITE_FAILED",
            )
            # Identifica qué tipo de error ocurrió y oculta información sensible si aparece en el mensaje.
            code = next((item for item in known if text.startswith(item)), "DEPENDENCY_NOT_FOUND" if isinstance(exc, FileNotFoundError) else "RUNTIME_DEPENDENCY_FAILED")
            #Revisa si el mensaje contiene algo sensible, como una clave de OpenAI.
            safe = "Error sanitizado durante la capacidad 03B." if any(x in text for x in ("sk-", "OPENAI_API_KEY", "openai_api_key")) else text
            return AgentResult(
                ## Si el 03B falla, devuelve un resultado de error, registra la causa y solicita detener esta etapa.
                execution_status=ExecutionStatus.FAILED, quality_status=QualityStatus.REJECTED,
                decision=DecisionInfo(code="QUANTITATIVE_EXTRACTION_FAILED", rationale="La capacidad 03B no pudo completar la ejecución."),
                quality_metrics={"technical": {}, "scientific": {}},
                warnings=(AgentWarning(code=code, severity=WarningSeverity.ERROR, blocking=True, message=safe),),
                failure_reason_codes=(code,),
                requested_transition=RequestedTransition(action=TransitionAction.HALT_STAGE, target_stage=None, reason_code=code, requires_human_confirmation=False),
                output_artifacts={}, tool_usage=ToolUsage(), attempt_number=1,
                started_at=started, completed_at=datetime.now(timezone.utc).isoformat(),
                error={"type": type(exc).__name__, "message": safe, "stage": STAGE_NAME},
            )
