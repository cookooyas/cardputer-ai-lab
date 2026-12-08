#include "storage/byte_reader.h"
#include "profiles/hardware_profile.h"
#include "labs/nn/stream_model_lab.h"

#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cstdint>

using namespace tinyai;

// ==========================================
// HostFileReader 클래스 선언
// ==========================================

class HostFileReader : public ByteReader
{

private:
    std::ifstream file_;

    std::size_t size_ = 0;

public:
    explicit HostFileReader(const char *path);

    std::size_t size() const override;

    bool read_at(
        std::size_t offset,
        void *destination,
        std::size_t bytes) override;
};

// ==========================================
// HostFileReader 구현
// ==========================================

HostFileReader::HostFileReader(const char *path)
    : file_(path, std::ios::binary | std::ios::ate)
{

    if (file_)
    {

        std::streamoff end = file_.tellg();

        if (end >= 0)
        {

            size_ = static_cast<std::size_t>(end);
        }
    }
}

std::size_t HostFileReader::size() const
{

    return size_;
}

bool HostFileReader::read_at(
    std::size_t offset,
    void *destination,
    std::size_t bytes)
{

    // 파일 범위 검사
    if (!destination ||
        offset > size_ ||
        bytes > size_ - offset)
    {

        return false;
    }

    // 파일 읽기 위치 이동
    file_.seekg(
        static_cast<std::streamoff>(offset),
        std::ios::beg);

    if (!file_)
    {

        return false;
    }

    // 지정된 메모리 주소에 데이터 기록
    file_.read(
        static_cast<char *>(destination),
        static_cast<std::streamsize>(bytes));

    return static_cast<bool>(file_);
}

// ==========================================
// Windows 시간 측정 함수
// ==========================================

std::uint32_t host_now_us()
{

    auto now =
        std::chrono::steady_clock::now();

    auto duration =
        now.time_since_epoch();

    return static_cast<std::uint32_t>(
        std::chrono::duration_cast<
            std::chrono::microseconds>(duration)
            .count());
}

// ==========================================
// Main
// ==========================================

int main(int argc, char *argv[])
{

    // 1. 실행 파라미터 검증
    if (argc != 3 ||
        std::strcmp(argv[1], "--profile") != 0)
    {

        std::printf(
            "Usage: --profile windows|cardputer\n");

        return 1;
    }

    bool windows =
        std::strcmp(argv[2], "windows") == 0;

    bool cardputer =
        std::strcmp(argv[2], "cardputer") == 0;

    if (!windows && !cardputer)
    {

        return 1;
    }

    // 2. Hardware Profile 선택
    HardwareProfile profile =
        windows
            ? windows_profile()
            : cardputer_profile();

    // 3. 모델 파일 열기
    HostFileReader reader(
        "model_artifacts/stream_model.bin");

    // 4. Arena 메모리 확보
    void *buffer = std::malloc(
        profile.arena_bytes);

    if (!buffer)
    {

        std::printf("Arena allocation failed\n");

        return 1;
    }

    // 5. 공통 추론 로직 실행
    char report[384] = {};

    bool passed = format_stream_model_report(
        reader,
        buffer,
        profile,
        report,
        sizeof(report),
        host_now_us);

    // 6. 결과 출력
    std::printf("%s", report);

    // 7. 메모리 반환
    std::free(buffer);

    return passed ? 0 : 1;
}