import { app } from "/scripts/app.js";

const TARGET_NODE_TYPES = new Set(["LLMPromptAssistant", "LLMFetchModelList"]);
const API_KEY_WIDGET_NAME = "api_key";

function getWidgetIndex(node) {
    if (!Array.isArray(node.widgets_values)) {
        return -1;
    }

    const widgetInputs = Array.isArray(node.inputs)
        ? node.inputs.filter((input) => input?.widget?.name)
        : [];
    const apiKeyInputIndex = widgetInputs.findIndex(
        (input) => input.widget.name === API_KEY_WIDGET_NAME
    );

    if (apiKeyInputIndex >= 0) {
        return apiKeyInputIndex;
    }

    const fallbackIndex = node.type === "LLMFetchModelList" ? 2 : 6;
    return node.widgets_values.length > fallbackIndex ? fallbackIndex : -1;
}

function sanitizeWorkflow(workflow) {
    if (!workflow || !Array.isArray(workflow.nodes)) {
        return workflow;
    }

    for (const node of workflow.nodes) {
        if (!TARGET_NODE_TYPES.has(node?.type)) {
            continue;
        }

        const widgetIndex = getWidgetIndex(node);
        if (widgetIndex >= 0) {
            node.widgets_values[widgetIndex] = "";
        }
    }

    return workflow;
}

app.registerExtension({
    name: "comfyui_LLM_assistant.exportSanitizer",

    setup() {
        const graph = app.graph;
        if (!graph || typeof graph.serialize !== "function") {
            console.warn("LLM Assistant export sanitizer could not find graph.serialize().");
            return;
        }

        if (graph.__llmAssistantExportSanitizerInstalled) {
            return;
        }
        graph.__llmAssistantExportSanitizerInstalled = true;

        const originalSerialize = graph.serialize.bind(graph);
        graph.serialize = (...args) => sanitizeWorkflow(originalSerialize(...args));
    },
});
