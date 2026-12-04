{{- define "nazeer.name" -}}{{ .Release.Name | trunc 40 | trimSuffix "-" }}{{- end -}}

{{- define "nazeer.labels" -}}
app.kubernetes.io/name: nazeer
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end -}}

{{- define "nazeer.databaseSecret" -}}
{{- if .Values.postgres.enabled -}}{{ include "nazeer.name" . }}-database{{- else -}}
{{ required "set databaseUrlSecret when postgres.enabled is false" .Values.databaseUrlSecret }}{{- end -}}
{{- end -}}

{{- define "nazeer.env" -}}
- name: NAZEER_DATABASE_URL
  valueFrom: {secretKeyRef: {name: {{ include "nazeer.databaseSecret" . }}, key: url}}
{{- if .Values.observability.enabled }}
- name: OTEL_EXPORTER_OTLP_ENDPOINT
  value: http://{{ include "nazeer.name" . }}-jaeger:4318
{{- end }}
{{- if .Values.llm.url }}
- {name: NAZEER_LLM_URL, value: {{ .Values.llm.url | quote }}}
- {name: NAZEER_LLM_MODEL, value: {{ required "set llm.model with llm.url" .Values.llm.model | quote }}}
{{- end }}
{{- end -}}

{{- define "nazeer.containerSecurity" -}}
allowPrivilegeEscalation: false
readOnlyRootFilesystem: true
capabilities: {drop: [ALL]}
{{- end -}}

{{- define "nazeer.podSecurity" -}}
runAsNonRoot: true
runAsUser: 10001
runAsGroup: 10001
seccompProfile: {type: RuntimeDefault}
{{- end -}}
