#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>

#include "storage/byte_reader.h"
#include "memory/memory_arena.h"

namespace tinyai
{

    class NeuralLanguageModel
    {

    private:
        ByteReader &reader_;

        // 모델 구조
        std::size_t v_ = 0;
        std::size_t c_ = 0;
        std::size_t e_ = 0;
        std::size_t h_ = 0;
        std::size_t in_ = 0;

        // 모델 파일 내부의 데이터 위치
        std::size_t emb_ = 0;
        std::size_t w1_ = 0;
        std::size_t b1_ = 0;
        std::size_t w2_ = 0;
        std::size_t b2_ = 0;

        // RAM에 할당하는 작업 공간
        char *vocab_ = nullptr;
        std::uint32_t *ids_ = nullptr;

        float *x_ = nullptr;
        float *hidden_ = nullptr;
        float *logits_ = nullptr;
        float *row_ = nullptr;

        // I/O 통계
        std::size_t reads_ = 0;
        std::size_t bytes_ = 0;

        bool ready_ = false;
        bool started_ = false;

        bool read(
            std::size_t offset,
            void *dst,
            std::size_t bytes)
        {

            if (!reader_.read_at(offset, dst, bytes))
            {
                return false;
            }

            ++reads_;
            bytes_ += bytes;

            return true;
        }

        static std::uint32_t u32(
            const unsigned char *p)
        {

            return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) | (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
        }

        static float *floats(
            MemoryArena &arena,
            std::size_t n)
        {

            return static_cast<float *>(
                arena.allocate(
                    n * sizeof(float),
                    alignof(float)));
        }

        int token_id(char ch) const
        {

            for (std::size_t i = 0; i < v_; ++i)
            {

                if (vocab_[i] == ch)
                {
                    return static_cast<int>(i);
                }
            }

            return -1;
        }

        // 가중치를 한 행씩 읽으며 Dense 연산
        bool dense(
            const float *input,
            std::size_t n,
            float *output,
            std::size_t m,
            std::size_t weights,
            std::size_t biases,
            bool activation)
        {

            if (!read(
                    biases,
                    output,
                    m * sizeof(float)))
            {
                return false;
            }

            for (std::size_t i = 0; i < m; ++i)
            {

                if (!read(
                        weights + i * n * sizeof(float),
                        row_,
                        n * sizeof(float)))
                {
                    return false;
                }

                float sum = output[i];

                for (std::size_t j = 0; j < n; ++j)
                {
                    sum += row_[j] * input[j];
                }

                output[i] = activation
                                ? std::tanh(sum)
                                : sum;

                if (!std::isfinite(output[i]))
                {
                    return false;
                }
            }

            return true;
        }

    public:
        explicit NeuralLanguageModel(
            ByteReader &reader) : reader_(reader) {}

        // 모델 헤더 읽기 및 작업 공간 준비
        bool init(MemoryArena &arena)
        {

            static_assert(
                sizeof(float) == 4,
                "FP32 required");

            unsigned char header[20];

            if (!read(0, header, sizeof(header)))
            {
                return false;
            }

            if (std::memcmp(header, "NLM1", 4) != 0)
            {
                return false;
            }

            v_ = u32(header + 4);
            c_ = u32(header + 8);
            e_ = u32(header + 12);
            h_ = u32(header + 16);

            // 비정상적인 모델 크기 방지
            if (!v_ || v_ > 128 || !c_ || c_ > 64 || !e_ || e_ > 128 || !h_ || h_ > 256)
            {

                return false;
            }

            in_ = c_ * e_;

            // 가중치별 파일 위치 계산
            emb_ = 20 + v_;

            w1_ = emb_ + v_ * e_ * 4;

            b1_ = w1_ + h_ * in_ * 4;

            w2_ = b1_ + h_ * 4;

            b2_ = w2_ + v_ * h_ * 4;

            if (reader_.size() != b2_ + v_ * 4)
            {
                return false;
            }

            // 작업 공간 할당
            vocab_ = static_cast<char *>(
                arena.allocate(v_));

            ids_ = static_cast<std::uint32_t *>(
                arena.allocate(
                    c_ * sizeof(std::uint32_t),
                    alignof(std::uint32_t)));

            x_ = floats(arena, in_);
            hidden_ = floats(arena, h_);
            logits_ = floats(arena, v_);

            row_ = floats(
                arena,
                in_ > h_ ? in_ : h_);

            if (!vocab_ || !ids_ || !x_ || !hidden_ || !logits_ || !row_)
            {

                return false;
            }

            // Tokenizer 읽기
            if (!read(20, vocab_, v_))
            {
                return false;
            }

            // ASCII 및 중복 토큰 검사
            for (std::size_t i = 0; i < v_; ++i)
            {

                if (
                    static_cast<unsigned char>(vocab_[i]) >= 128 || vocab_[i] == '\0')
                {
                    return false;
                }

                for (std::size_t j = 0; j < i; ++j)
                {

                    if (vocab_[i] == vocab_[j])
                    {
                        return false;
                    }
                }
            }

            ready_ = true;

            return true;
        }

        // 사용자 입력 준비
        bool start(const char *prompt)
        {

            started_ = false;

            if (!ready_ || !prompt)
            {
                return false;
            }

            std::size_t n = std::strlen(prompt);

            if (n < c_)
            {
                return false;
            }

            for (std::size_t i = 0; i < n; ++i)
            {

                int id = token_id(prompt[i]);

                if (id < 0)
                {
                    return false;
                }

                if (i >= n - c_)
                {

                    ids_[i - (n - c_)] =
                        static_cast<std::uint32_t>(id);
                }
            }

            started_ = true;

            return true;
        }

        // 다음 토큰 하나 생성
        bool next(char &result)
        {

            if (!started_)
            {
                return false;
            }

            // 1. Embedding
            for (std::size_t i = 0; i < c_; ++i)
            {

                if (!read(
                        emb_ + ids_[i] * e_ * 4,
                        x_ + i * e_,
                        e_ * 4))
                {
                    return false;
                }
            }

            // 2. Hidden Layer
            if (!dense(
                    x_,
                    in_,
                    hidden_,
                    h_,
                    w1_,
                    b1_,
                    true))
            {
                return false;
            }

            // 3. Output Layer
            if (!dense(
                    hidden_,
                    h_,
                    logits_,
                    v_,
                    w2_,
                    b2_,
                    false))
            {
                return false;
            }

            // 4. Argmax
            std::size_t best = 0;

            for (std::size_t i = 1; i < v_; ++i)
            {

                if (logits_[i] > logits_[best])
                {
                    best = i;
                }
            }

            // 5. Decode
            result = vocab_[best];

            // 6. 다음 생성에 사용할 Context 갱신
            for (std::size_t i = 1; i < c_; ++i)
            {

                ids_[i - 1] = ids_[i];
            }

            ids_[c_ - 1] =
                static_cast<std::uint32_t>(best);

            return true;
        }

        std::size_t reads() const
        {
            return reads_;
        }

        std::size_t bytes_read() const
        {
            return bytes_;
        }
    };

}