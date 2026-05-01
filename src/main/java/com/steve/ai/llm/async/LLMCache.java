package com.steve.ai.llm.async;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.locks.ReentrantReadWriteLock;

/**
 * LRU cache for LLM responses using built-in Java collections.
 *
 * <p>Caches LLM responses to reduce API calls and costs. Cache key is a SHA-256 hash
 * of the combination of provider, model, and prompt.</p>
 *
 * <p><b>Cache Configuration:</b></p>
 * <ul>
 *   <li>Maximum size: 500 entries (~25MB estimated)</li>
 *   <li>TTL: 5 minutes (expireAfterWrite)</li>
 *   <li>Eviction: LRU (Least Recently Used)</li>
 *   <li>Stats: Enabled for monitoring hit/miss rates</li>
 * </ul>
 *
 * <p><b>Thread Safety:</b> Uses ReentrantReadWriteLock for concurrent access</p>
 *
 * @since 1.1.0
 */
public class LLMCache {

    private static final Logger LOGGER = LoggerFactory.getLogger(LLMCache.class);

    private static final int MAX_CACHE_SIZE = 500;
    private static final long TTL_MS = 5 * 60 * 1000; // 5 minutes in milliseconds

    private final Map<String, CacheEntry> cache;
    private final ReentrantReadWriteLock lock = new ReentrantReadWriteLock();

    // Stats tracking
    private long hitCount = 0;
    private long missCount = 0;
    private long evictionCount = 0;

    /**
     * Constructs a new LLMCache with default configuration.
     */
    public LLMCache() {
        LOGGER.info("Initializing LLM cache (max size: {}, TTL: {} minutes)", MAX_CACHE_SIZE, TTL_MS / 60000);

        // LinkedHashMap with access-order for LRU eviction
        this.cache = new LinkedHashMap<>(16, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<String, CacheEntry> eldest) {
                if (size() > MAX_CACHE_SIZE) {
                    evictionCount++;
                    return true;
                }
                return false;
            }
        };

        LOGGER.info("LLM cache initialized successfully");
    }

    /**
     * Retrieves a cached response if available and not expired.
     *
     * @param prompt     The prompt text (used in cache key)
     * @param model      The model name (used in cache key)
     * @param providerId The provider ID (used in cache key)
     * @return Optional containing cached response, or empty if cache miss
     */
    public Optional<LLMResponse> get(String prompt, String model, String providerId) {
        String key = generateKey(prompt, model, providerId);

        lock.readLock().lock();
        try {
            CacheEntry entry = cache.get(key);

            if (entry != null && !entry.isExpired()) {
                hitCount++;
                LOGGER.debug("Cache HIT for provider={}, model={}, promptHash={}",
                    providerId, model, key.substring(0, 8));
                return Optional.of(entry.response);
            } else if (entry != null) {
                // Expired entry - will be cleaned up on next write
                LOGGER.debug("Cache EXPIRED for provider={}, model={}", providerId, model);
            }
        } finally {
            lock.readLock().unlock();
        }

        // Remove expired entry
        if (cache.containsKey(key)) {
            lock.writeLock().lock();
            try {
                CacheEntry entry = cache.get(key);
                if (entry != null && entry.isExpired()) {
                    cache.remove(key);
                }
            } finally {
                lock.writeLock().unlock();
            }
        }

        missCount++;
        LOGGER.debug("Cache MISS for provider={}, model={}, promptHash={}",
            providerId, model, key.substring(0, 8));
        return Optional.empty();
    }

    /**
     * Stores a response in the cache.
     *
     * @param prompt     The prompt text (used in cache key)
     * @param model      The model name (used in cache key)
     * @param providerId The provider ID (used in cache key)
     * @param response   The response to cache
     */
    public void put(String prompt, String model, String providerId, LLMResponse response) {
        String key = generateKey(prompt, model, providerId);

        // Mark response as cached
        LLMResponse cachedResponse = response.withCacheFlag(true);

        lock.writeLock().lock();
        try {
            cache.put(key, new CacheEntry(cachedResponse));
        } finally {
            lock.writeLock().unlock();
        }

        LOGGER.debug("Cached response for provider={}, model={}, promptHash={}, tokens={}",
            providerId, model, key.substring(0, 8), response.getTokensUsed());
    }

    /**
     * Generates a cache key from prompt, model, and provider using SHA-256.
     */
    private String generateKey(String prompt, String model, String providerId) {
        String composite = providerId + ":" + model + ":" + prompt;
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            byte[] hash = digest.digest(composite.getBytes(StandardCharsets.UTF_8));
            StringBuilder hexString = new StringBuilder();
            for (byte b : hash) {
                String hex = Integer.toHexString(0xff & b);
                if (hex.length() == 1) hexString.append('0');
                hexString.append(hex);
            }
            return hexString.toString();
        } catch (NoSuchAlgorithmException e) {
            // SHA-256 is always available in Java
            throw new RuntimeException("SHA-256 not available", e);
        }
    }

    /**
     * Returns cache statistics snapshot.
     */
    public CacheStatsSnapshot getStats() {
        return new CacheStatsSnapshot(hitCount, missCount, evictionCount, size());
    }

    /**
     * Returns the approximate number of entries in the cache.
     */
    public long size() {
        lock.readLock().lock();
        try {
            return cache.size();
        } finally {
            lock.readLock().unlock();
        }
    }

    /**
     * Invalidates all entries in the cache.
     */
    public void clear() {
        lock.writeLock().lock();
        try {
            long sizeBefore = cache.size();
            cache.clear();
            LOGGER.info("Cache cleared, removed ~{} entries", sizeBefore);
        } finally {
            lock.writeLock().unlock();
        }
    }

    /**
     * Logs current cache statistics at INFO level.
     */
    public void logStats() {
        CacheStatsSnapshot stats = getStats();
        double hitRate = stats.totalRequests() > 0 ? (double) stats.hits() / stats.totalRequests() * 100 : 0;
        LOGGER.info("LLM Cache Stats - Size: ~{}/{}, Hit Rate: {:.2f}%, Hits: {}, Misses: {}, Evictions: {}",
            size(),
            MAX_CACHE_SIZE,
            hitRate,
            stats.hits(),
            stats.misses(),
            stats.evictions()
        );
    }

    /**
     * Internal cache entry wrapping a response with a timestamp for TTL.
     */
    private class CacheEntry {
        final LLMResponse response;
        final long createdAt;

        CacheEntry(LLMResponse response) {
            this.response = response;
            this.createdAt = System.currentTimeMillis();
        }

        boolean isExpired() {
            return System.currentTimeMillis() - createdAt > TTL_MS;
        }
    }

    /**
     * Immutable snapshot of cache statistics.
     */
    public record CacheStatsSnapshot(long hits, long misses, long evictions, long size) {
        public long totalRequests() {
            return hits + misses;
        }

        public double hitRate() {
            long total = totalRequests();
            return total > 0 ? (double) hits / total : 0.0;
        }
    }
}
