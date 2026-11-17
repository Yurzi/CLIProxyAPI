package common

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/MoeForge/moego/ojson"
	"github.com/router-for-me/CLIProxyAPI/v8/internal/thinking"
)

// ApplyOpenAIModalitiesToGeminiDoc maps OpenAI-style modalities (e.g. ["text", "image"])
// onto Gemini generationConfig.responseModalities at targetPath.
func ApplyOpenAIModalitiesToGeminiDoc(outDoc *ojson.Doc, targetPath string, mods ojson.Result) {
	if outDoc == nil || !mods.Exists() || !mods.IsArray() {
		return
	}
	var responseMods []string
	seen := make(map[string]bool, 2)
	for _, m := range mods.Array() {
		switch strings.ToLower(strings.TrimSpace(m.String())) {
		case "text":
			if !seen["TEXT"] {
				seen["TEXT"] = true
				responseMods = append(responseMods, "TEXT")
			}
		case "image":
			if !seen["IMAGE"] {
				seen["IMAGE"] = true
				responseMods = append(responseMods, "IMAGE")
			}
		}
	}
	if len(responseMods) > 0 {
		_ = outDoc.Set(targetPath, responseMods)
	}
}

// ApplyOpenAIImageConfigToGeminiDoc maps OpenRouter/OpenAI-style image_config fields
// onto Gemini generationConfig.imageConfig at targetPath, normalizing Nano Banana 3
// parameters (imageSize including 8K and custom WIDTHxHEIGHT, background, task, and
// imageOutputOptions) while passing through any additional keys in camelCase.
func ApplyOpenAIImageConfigToGeminiDoc(outDoc *ojson.Doc, targetPath string, imgCfg ojson.Result, modelName string) {
	applyOpenAIImageFieldsToGeminiDoc(outDoc, targetPath, imgCfg, modelName, true)
}

// ApplyOpenAIImageGenerationToolToGeminiDoc maps OpenAI Responses image_generation tool
// options onto Gemini generationConfig.imageConfig at targetPath without leaking
// OpenAI tool-envelope keys such as type, action, model, or input_image_mask.
func ApplyOpenAIImageGenerationToolToGeminiDoc(outDoc *ojson.Doc, targetPath string, tool ojson.Result, modelName string) {
	if outDoc == nil || !tool.Exists() || !tool.IsObject() {
		return
	}
	applyOpenAIImageFieldsToGeminiDoc(outDoc, targetPath, tool, modelName, false)
	if nested := tool.Get("image_config"); nested.Exists() && nested.IsObject() {
		applyOpenAIImageFieldsToGeminiDoc(outDoc, targetPath, nested, modelName, true)
	}
	if nested := tool.Get("imageConfig"); nested.Exists() && nested.IsObject() {
		applyOpenAIImageFieldsToGeminiDoc(outDoc, targetPath, nested, modelName, true)
	}
}

// ApplyOpenAIChatImageGenerationToolsToGeminiDoc handles OpenAI Chat Completions
// requests that enable image generation via tools (type: "image_generation") or
// tool_choice ("image_generation" or {"type": "image_generation"}), updating
// generationConfigPath.imageConfig and ensuring responseModalities includes IMAGE and TEXT.
func ApplyOpenAIChatImageGenerationToolsToGeminiDoc(outDoc *ojson.Doc, generationConfigPath string, root ojson.Result, modelName string) {
	if outDoc == nil || !root.Exists() {
		return
	}
	imageConfigPath := generationConfigPath + ".imageConfig"
	modalitiesPath := generationConfigPath + ".responseModalities"
	hasImageGeneration := false

	if tools := root.Get("tools"); tools.Exists() && tools.IsArray() {
		for _, tool := range tools.Array() {
			if strings.EqualFold(strings.TrimSpace(tool.Get("type").String()), "image_generation") {
				hasImageGeneration = true
				ApplyOpenAIImageGenerationToolToGeminiDoc(outDoc, imageConfigPath, tool, modelName)
			}
		}
	}
	choice := root.Get("tool_choice")
	if choice.Type == ojson.String && strings.EqualFold(strings.TrimSpace(choice.String()), "image_generation") {
		hasImageGeneration = true
	} else if choice.IsObject() && strings.EqualFold(strings.TrimSpace(choice.Get("type").String()), "image_generation") {
		hasImageGeneration = true
		ApplyOpenAIImageGenerationToolToGeminiDoc(outDoc, imageConfigPath, choice, modelName)
	}
	if !hasImageGeneration {
		return
	}

	var modalities []string
	seen := make(map[string]bool, 2)
	if existing := outDoc.Get(modalitiesPath); existing.Exists() && existing.IsArray() {
		for _, mod := range existing.Array() {
			norm := strings.ToUpper(strings.TrimSpace(mod.String()))
			if norm != "" && !seen[norm] {
				seen[norm] = true
				modalities = append(modalities, norm)
			}
		}
	}
	for _, required := range []string{"IMAGE", "TEXT"} {
		if !seen[required] {
			seen[required] = true
			modalities = append(modalities, required)
		}
	}
	_ = outDoc.Set(modalitiesPath, modalities)
}

// ApplyOpenAIImageFormatToInteractionsDoc maps OpenAI modalities, image_config,
// and image_generation tools onto Interactions API response_format entries.
func ApplyOpenAIImageFormatToInteractionsDoc(outDoc *ojson.Doc, root ojson.Result, modelName string) {
	if outDoc == nil || !root.Exists() {
		return
	}
	var modalities []string
	seenModalities := make(map[string]bool, 2)
	if mods := root.Get("modalities"); mods.Exists() && mods.IsArray() {
		for _, mod := range mods.Array() {
			normalized := strings.ToLower(strings.TrimSpace(mod.String()))
			if normalized == "" || seenModalities[normalized] {
				continue
			}
			seenModalities[normalized] = true
			modalities = append(modalities, normalized)
		}
	}

	tempDoc := ojson.NewDocString(`{}`)
	hasImageGeneration := false
	explicitImageToolChoice := false
	var candidateCount int64

	if tools := root.Get("tools"); tools.Exists() && tools.IsArray() {
		for _, tool := range tools.Array() {
			if strings.EqualFold(strings.TrimSpace(tool.Get("type").String()), "image_generation") {
				hasImageGeneration = true
				ApplyOpenAIImageGenerationToolToGeminiDoc(tempDoc, "imageConfig", tool, modelName)
				if n := tool.Get("n"); n.Exists() && n.Type == ojson.Number && n.Int() > candidateCount {
					candidateCount = n.Int()
				}
			}
		}
	}
	choice := root.Get("tool_choice")
	if choice.Type == ojson.String && strings.EqualFold(strings.TrimSpace(choice.String()), "image_generation") {
		hasImageGeneration = true
		explicitImageToolChoice = true
	} else if choice.IsObject() && strings.EqualFold(strings.TrimSpace(choice.Get("type").String()), "image_generation") {
		hasImageGeneration = true
		explicitImageToolChoice = true
		ApplyOpenAIImageGenerationToolToGeminiDoc(tempDoc, "imageConfig", choice, modelName)
		if n := choice.Get("n"); n.Exists() && n.Type == ojson.Number && n.Int() > candidateCount {
			candidateCount = n.Int()
		}
	}
	if imgCfg := root.Get("image_config"); imgCfg.Exists() && imgCfg.IsObject() {
		ApplyOpenAIImageConfigToGeminiDoc(tempDoc, "imageConfig", imgCfg, modelName)
	} else if imgCfgCamel := root.Get("imageConfig"); imgCfgCamel.Exists() && imgCfgCamel.IsObject() {
		ApplyOpenAIImageConfigToGeminiDoc(tempDoc, "imageConfig", imgCfgCamel, modelName)
	}
	if candidateCount > 1 {
		_ = outDoc.Set("generation_config.candidate_count", candidateCount)
	}

	if hasImageGeneration {
		if explicitImageToolChoice && len(modalities) == 0 {
			seenModalities["image"] = true
			modalities = append(modalities, "image")
		} else {
			for _, reqMod := range []string{"image", "text"} {
				if !seenModalities[reqMod] {
					seenModalities[reqMod] = true
					modalities = append(modalities, reqMod)
				}
			}
		}
	}

	imgOpts := tempDoc.Get("imageConfig")
	hasImgOpts := imgOpts.Exists() && imgOpts.IsObject() && len(imgOpts.Map()) > 0
	if len(modalities) == 0 && !hasImgOpts {
		return
	}

	buildImageEntry := func() []byte {
		entryDoc := ojson.NewDocString(`{"type":"image"}`)
		if hasImgOpts {
			if ar := firstStringField(imgOpts, "aspectRatio", "aspect_ratio"); ar != "" {
				_ = entryDoc.Set("aspect_ratio", ar)
			}
			if sz := firstStringField(imgOpts, "imageSize", "image_size"); sz != "" {
				_ = entryDoc.Set("image_size", sz)
			}
		}
		return entryDoc.Bytes()
	}

	var entries [][]byte
	addedImage := false
	for _, mod := range modalities {
		if mod == "image" {
			entries = append(entries, buildImageEntry())
			addedImage = true
			continue
		}
		entryDoc := ojson.NewDocString(`{"type":""}`)
		_ = entryDoc.Set("type", mod)
		entries = append(entries, entryDoc.Bytes())
	}
	if hasImgOpts && !addedImage {
		entries = append(entries, buildImageEntry())
	}

	if len(entries) == 1 {
		_ = outDoc.SetRawBytes("response_format", entries[0])
	} else if len(entries) > 1 {
		outDoc.SetRaw("response_format", "[]")
		for _, entry := range entries {
			_ = outDoc.SetRawBytes("response_format.-1", entry)
		}
	}
}

func applyOpenAIImageFieldsToGeminiDoc(outDoc *ojson.Doc, targetPath string, obj ojson.Result, modelName string, forwardExtras bool) {
	if outDoc == nil || !obj.Exists() || !obj.IsObject() {
		return
	}

	if ar := firstStringField(obj, "aspect_ratio", "aspectRatio"); ar != "" {
		_ = outDoc.Set(targetPath+".aspectRatio", ar)
	}

	explicitSize := firstStringField(obj, "image_size", "imageSize", "resolution")
	if explicitSize != "" {
		if norm := normalizeGeminiImageSize(explicitSize); norm != "" {
			_ = outDoc.Set(targetPath+".imageSize", norm)
		}
	} else if w, h, ok := parsePositiveDimensions(obj); ok {
		_ = outDoc.Set(targetPath+".imageSize", fmt.Sprintf("%dx%d", w, h))
	} else if rawSize := firstStringField(obj, "size"); rawSize != "" && !strings.EqualFold(rawSize, "auto") {
		applyOpenAIImageSizeField(outDoc, targetPath, rawSize, modelName)
	}

	if bg := firstStringField(obj, "background"); bg != "" {
		_ = outDoc.Set(targetPath+".background", normalizeGeminiImageBackground(bg))
	}
	if task := firstStringField(obj, "task"); task != "" {
		_ = outDoc.Set(targetPath+".task", normalizeGeminiImageTask(task))
	}

	if optsObj := firstObjectField(obj, "image_output_options", "imageOutputOptions"); optsObj.Exists() {
		optsObj.ForEach(func(k, v ojson.Result) bool {
			key := strings.TrimSpace(k.String())
			if key == "" {
				return true
			}
			camel := snakeToCamel(key)
			if camel == "mimeType" && v.Type == ojson.String {
				if mt := normalizeGeminiImageOutputMIMEType(v.String()); mt != "" {
					_ = outDoc.Set(targetPath+".imageOutputOptions.mimeType", mt)
				}
				return true
			}
			_ = outDoc.SetRaw(targetPath+".imageOutputOptions."+camel, v.Raw)
			return true
		})
	}
	if mimeRaw := firstStringField(obj, "output_mime_type", "mime_type", "mimeType", "output_format", "outputFormat"); mimeRaw != "" {
		if mt := normalizeGeminiImageOutputMIMEType(mimeRaw); mt != "" {
			_ = outDoc.Set(targetPath+".imageOutputOptions.mimeType", mt)
		}
	}
	if comp := firstNumberField(obj, "output_compression", "compression_quality", "compressionQuality"); comp.Exists() {
		_ = outDoc.SetRaw(targetPath+".imageOutputOptions.compressionQuality", comp.Raw)
	}

	if !forwardExtras {
		return
	}

	obj.ForEach(func(k, v ojson.Result) bool {
		key := strings.TrimSpace(k.String())
		if key == "" {
			return true
		}
		switch key {
		case "aspect_ratio", "aspectRatio",
			"image_size", "imageSize", "resolution", "size", "width", "height",
			"background", "task",
			"image_output_options", "imageOutputOptions",
			"output_mime_type", "mime_type", "mimeType", "output_format", "outputFormat",
			"output_compression", "compression_quality", "compressionQuality":
			return true
		}
		camel := snakeToCamel(key)
		if camel != "" {
			_ = outDoc.SetRaw(targetPath+"."+camel, v.Raw)
		}
		return true
	})
}

func applyOpenAIImageSizeField(outDoc *ojson.Doc, targetPath, rawSize, modelName string) {
	trimmed := strings.TrimSpace(rawSize)
	if trimmed == "" || strings.EqualFold(trimmed, "auto") {
		return
	}
	if isPresetResolutionTier(trimmed) {
		_ = outDoc.Set(targetPath+".imageSize", strings.ToUpper(trimmed))
		return
	}
	if w, h, ok := parseWidthByHeight(trimmed); ok {
		if modelSupportsCustomImageDimensions(modelName) {
			_ = outDoc.Set(targetPath+".imageSize", fmt.Sprintf("%dx%d", w, h))
			return
		}
		if !outDoc.Get(targetPath + ".aspectRatio").Exists() {
			if ratio := aspectRatioFromDimensions(w, h); ratio != "" {
				_ = outDoc.Set(targetPath+".aspectRatio", ratio)
			}
		}
		return
	}
	_ = outDoc.Set(targetPath+".imageSize", trimmed)
}

func modelSupportsCustomImageDimensions(modelName string) bool {
	base := thinking.ParseSuffix(strings.TrimSpace(modelName)).ModelName
	if idx := strings.LastIndex(base, "/"); idx >= 0 {
		base = base[idx+1:]
	}
	base = strings.TrimPrefix(strings.ToLower(strings.TrimSpace(base)), "models/")
	return base == "gemini-nano-banana-3"
}

func isPresetResolutionTier(value string) bool {
	switch strings.ToUpper(strings.TrimSpace(value)) {
	case "1K", "2K", "4K", "8K":
		return true
	default:
		return false
	}
}

func normalizeGeminiImageSize(value string) string {
	trimmed := strings.TrimSpace(value)
	if trimmed == "" {
		return ""
	}
	if isPresetResolutionTier(trimmed) {
		return strings.ToUpper(trimmed)
	}
	if w, h, ok := parseWidthByHeight(trimmed); ok {
		return fmt.Sprintf("%dx%d", w, h)
	}
	return trimmed
}

func parsePositiveDimensions(obj ojson.Result) (int, int, bool) {
	w := parsePositiveIntResult(obj.Get("width"))
	h := parsePositiveIntResult(obj.Get("height"))
	if w > 0 && h > 0 {
		return w, h, true
	}
	return 0, 0, false
}

func parsePositiveIntResult(r ojson.Result) int {
	if !r.Exists() {
		return 0
	}
	switch r.Type {
	case ojson.Number:
		v := int(r.Int())
		if v > 0 {
			return v
		}
	case ojson.String:
		v, errParse := strconv.Atoi(strings.TrimSpace(r.String()))
		if errParse == nil && v > 0 {
			return v
		}
	}
	return 0
}

func parseWidthByHeight(raw string) (int, int, bool) {
	normalized := strings.ToLower(strings.TrimSpace(raw))
	parts := strings.Split(normalized, "x")
	if len(parts) != 2 {
		return 0, 0, false
	}
	w, errW := strconv.Atoi(strings.TrimSpace(parts[0]))
	h, errH := strconv.Atoi(strings.TrimSpace(parts[1]))
	if errW != nil || errH != nil || w <= 0 || h <= 0 {
		return 0, 0, false
	}
	return w, h, true
}

func aspectRatioFromDimensions(w, h int) string {
	if w <= 0 || h <= 0 {
		return ""
	}
	g := gcdInt(w, h)
	rw, rh := w/g, h/g
	switch fmt.Sprintf("%d:%d", rw, rh) {
	case "1:1", "3:2", "2:3", "4:3", "3:4", "16:9", "9:16", "4:5", "5:4", "21:9":
		return fmt.Sprintf("%d:%d", rw, rh)
	}
	if w == 1792 && h == 1024 {
		return "16:9"
	}
	if w == 1024 && h == 1792 {
		return "9:16"
	}
	return ""
}

func gcdInt(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

func normalizeGeminiImageBackground(raw string) string {
	trimmed := strings.TrimSpace(raw)
	switch strings.ToLower(trimmed) {
	case "auto":
		return "AUTO"
	case "opaque":
		return "OPAQUE"
	case "transparent":
		return "TRANSPARENT"
	default:
		return trimmed
	}
}

func normalizeGeminiImageTask(raw string) string {
	trimmed := strings.TrimSpace(raw)
	switch strings.ToLower(trimmed) {
	case "upscale":
		return "UPSCALE"
	case "svg_layering", "svg-layering":
		return "SVG_LAYERING"
	default:
		return trimmed
	}
}

func normalizeGeminiImageOutputMIMEType(raw string) string {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return ""
	}
	lower := strings.ToLower(trimmed)
	switch lower {
	case "png":
		return "image/png"
	case "jpeg", "jpg":
		return "image/jpeg"
	case "webp":
		return "image/webp"
	case "gif":
		return "image/gif"
	case "svg", "image/svg+xml":
		// SVG output is triggered by task="SVG_LAYERING", not imageOutputOptions.mimeType.
		return ""
	}
	if strings.HasPrefix(lower, "image/") {
		return trimmed
	}
	return ""
}

func firstStringField(obj ojson.Result, keys ...string) string {
	for _, k := range keys {
		if v := obj.Get(k); v.Exists() && v.Type == ojson.String {
			if s := strings.TrimSpace(v.String()); s != "" {
				return s
			}
		}
	}
	return ""
}

func firstNumberField(obj ojson.Result, keys ...string) ojson.Result {
	for _, k := range keys {
		if v := obj.Get(k); v.Exists() && v.Type == ojson.Number {
			return v
		}
	}
	return ojson.Result{}
}

func firstObjectField(obj ojson.Result, keys ...string) ojson.Result {
	for _, k := range keys {
		if v := obj.Get(k); v.Exists() && v.IsObject() {
			return v
		}
	}
	return ojson.Result{}
}

func snakeToCamel(key string) string {
	if !strings.Contains(key, "_") {
		return key
	}
	parts := strings.Split(key, "_")
	var b strings.Builder
	b.Grow(len(key))
	for _, part := range parts {
		if part == "" {
			continue
		}
		if b.Len() == 0 {
			b.WriteString(part)
			continue
		}
		if part[0] >= 'a' && part[0] <= 'z' {
			b.WriteByte(part[0] - ('a' - 'A'))
			b.WriteString(part[1:])
		} else {
			b.WriteString(part)
		}
	}
	return b.String()
}
