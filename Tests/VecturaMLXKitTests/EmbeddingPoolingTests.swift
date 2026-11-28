import Foundation
import MLX
import Testing
import VecturaKit
import VecturaMLXKit

@Test(
  "Sequence pooling gives the same embedding with or without padding",
  .enabled(if: ProcessInfo.processInfo.environment["ENABLE_MLX_TESTS"] == "1")
)
func sequencePoolingIgnoresPadding() async throws {
  let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }

  try """
    {"model_type":"nomic_bert","n_embd":2,"n_head":1,"n_layer":0,"vocab_size":3,"type_vocab_size":0}
    """.write(to: directory.appending(path: "config.json"), atomically: true, encoding: .utf8)
  try """
    {
      "normalizer": {"type":"Replace","pattern":{"String":"removed"},"content":""},
      "pre_tokenizer": {"type":"Whitespace"},
      "model": {"type":"WordLevel","vocab":{"[UNK]":0,"short":1,"long":2},"unk_token":"[UNK]"}
    }
    """.write(to: directory.appending(path: "tokenizer.json"), atomically: true, encoding: .utf8)
  try save(
    arrays: [
      "embeddings.word_embeddings.weight": MLXArray([Float(-1), 1, 1, -1, -2, 2], [3, 2]),
      "embeddings.norm.weight": MLXArray([Float(1), 1]),
      "embeddings.norm.bias": MLXArray([Float(0), 0]),
    ],
    url: directory.appending(path: "model.safetensors")
  )

  let embedder = try await MLXEmbedder(configuration: .init(directory: directory))
  let short = try await embedder.embed(text: "short")
  let long = try await embedder.embed(text: "long")
  let batch = try await embedder.embed(texts: ["short", "short long long"])
  try #require(batch.count == 2)
  #expect(try await embedder.dimension == 2)
  #expect(batch[0] == short)
  let expectedMean = zip(short, long).map { ($0 + 2 * $1) / 3 }
  #expect(batch[1].count == expectedMean.count)
  #expect(zip(batch[1], expectedMean).allSatisfy { abs($0 - $1) < 0.000_001 })

  await #expect(throws: VecturaError.self) {
    try await embedder.embed(texts: ["short", "removed"])
  }
}
