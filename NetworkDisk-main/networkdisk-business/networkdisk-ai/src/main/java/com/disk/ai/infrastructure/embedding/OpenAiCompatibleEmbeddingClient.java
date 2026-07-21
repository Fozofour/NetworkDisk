/*package com.disk.ai.infrastructure.embedding;

import com.disk.ai.exception.AiErrorCode;
import com.disk.ai.exception.AiException;
import com.disk.ai.infrastructure.config.AiProviderProperties;
import com.disk.ai.infrastructure.provider.OpenAiCompatibleClient;
import lombok.RequiredArgsConstructor;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;

import java.util.List;

@Component
@RequiredArgsConstructor
@ConditionalOnProperty(name = "com.disk.ai.provider.type", havingValue = "openai-compatible")
public class OpenAiCompatibleEmbeddingClient implements EmbeddingClient {

    private final OpenAiCompatibleClient openAiCompatibleClient;

    private final AiProviderProperties properties;

    @Override
    public int dimension() {
        return properties.getEmbeddingDimension();
    }

    @Override
    public float[] embed(String text) {
        List<float[]> results = embedAll(List.of(text));
        return results.isEmpty() ? new float[dimension()] : results.get(0);
    }

    @Override
    public List<float[]> embedAll(List<String> texts) {
        if (texts == null || texts.isEmpty()) {
            return List.of();
        }
        return openAiCompatibleClient.createEmbeddings(texts).stream()
                .map(this::validateDimension)
                .toList();
    }

    private float[] validateDimension(float[] vector) {
        if (vector.length != dimension()) {
            throw new AiException(
                    "Configured embedding dimension " + dimension() + " does not match provider response dimension " + vector.length,
                    AiErrorCode.MODEL_REQUEST_FAILED
            );
        }
        return vector;
    }
}*/

package com.disk.ai.infrastructure.embedding;

import com.disk.ai.exception.AiErrorCode;
import com.disk.ai.exception.AiException;
import com.disk.ai.infrastructure.config.AiProviderProperties;
import com.disk.ai.infrastructure.provider.OpenAiCompatibleClient;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.List;

@Slf4j
@Component
@RequiredArgsConstructor
@ConditionalOnProperty(name = "com.disk.ai.provider.type", havingValue = "openai-compatible")
public class OpenAiCompatibleEmbeddingClient implements EmbeddingClient {

    private static final int MAX_BATCH_SIZE = 20;

    private final OpenAiCompatibleClient openAiCompatibleClient;

    private final AiProviderProperties properties;

    @Override
    public int dimension() {
        return properties.getEmbeddingDimension();
    }

    @Override
    public float[] embed(String text) {
        List<float[]> results = embedAll(List.of(text));
        return results.isEmpty() ? new float[dimension()] : results.get(0);
    }

    //这个方法将大批量文本自动拆分成符合AI服务限制的小批次，逐批调用向量化接口，最后将所有向量合并返回。
    @Override
    public List<float[]> embedAll(List<String> texts) {
        if (texts == null || texts.isEmpty()) {
            return List.of();
        }

        int total = texts.size();

        if (total <= MAX_BATCH_SIZE) {
            log.info("Embedding {} texts in a single batch", total);
            return openAiCompatibleClient.createEmbeddings(texts).stream()
                    .map(this::validateDimension)
                    .toList();
        }

        List<float[]> allEmbeddings = new ArrayList<>();
        int totalBatches = (total + MAX_BATCH_SIZE - 1) / MAX_BATCH_SIZE;
        log.info("Embedding {} texts, splitting into {} batches (max {} per batch)",
                total, totalBatches, MAX_BATCH_SIZE);

        for (int i = 0; i < total; i += MAX_BATCH_SIZE) {
            int end = Math.min(i + MAX_BATCH_SIZE, total);
            List<String> batch = texts.subList(i, end);
            int batchIndex = (i / MAX_BATCH_SIZE) + 1;

            try {
                List<float[]> batchEmbeddings = openAiCompatibleClient.createEmbeddings(batch);
                List<float[]> validated = batchEmbeddings.stream()
                        .map(this::validateDimension)
                        .toList();

                if (validated.size() != batch.size()) {
                    throw new AiException(
                            String.format("Batch %d returned %d embeddings but expected %d",
                                    batchIndex, validated.size(), batch.size()),
                            null,  // cause
                            AiErrorCode.MODEL_REQUEST_FAILED
                    );
                }

                allEmbeddings.addAll(validated);
                log.info("Batch {}/{} completed, size: {}", batchIndex, totalBatches, batch.size());

            } catch (Exception e) {
                log.error("Failed to embed batch {}/{}", batchIndex, totalBatches, e);
                throw new AiException(
                        String.format("Failed to embed batch %d/%d", batchIndex, totalBatches),
                        e,  // cause
                        AiErrorCode.MODEL_REQUEST_FAILED
                );
            }
        }

        log.info("Embedding completed successfully, total: {}", allEmbeddings.size());
        return allEmbeddings;
    }

    private float[] validateDimension(float[] vector) {
        if (vector.length != dimension()) {
            throw new AiException(
                    "Configured embedding dimension " + dimension() + " does not match provider response dimension " + vector.length,
                    null,
                    AiErrorCode.MODEL_REQUEST_FAILED
            );
        }
        return vector;
    }
}
