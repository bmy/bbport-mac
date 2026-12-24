// SPDX-FileCopyrightText: Copyright 2026 bbport contributors
// SPDX-License-Identifier: GPL-2.0-or-later
// bb-probe --scan-shaders: the OrbShdr parser and the DCX inflater (render/shader_scan.h).
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include <miniz.h>

#include "common/types.h"
#include "render/shader_psarc.h"
#include "render/shader_scan.h"
#include "render/shader_ttdat.h"

namespace {

int failures = 0;

void Check(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

/// One block at `header`, with `length` bytes of code and `padding` bytes between it and the
/// block; the code's leading s_mov_b32 vcc_hi points back at the block's offset.
std::vector<u8> ProgramBuffer(u64 hash, u32 type, u32 length, u32 padding, size_t header,
                              u64* code_at = nullptr) {
    std::vector<u8> data(header + 64);
    const size_t offset = length + padding;
    const size_t code = header - offset;
    const u32 literal = u32(offset / 8 - 1);
    u32 first[2] = {0xBEEB03FFu, literal};
    std::memcpy(data.data() + code, first, sizeof(first));
    const u32 bits = (type << 2) | (length << 8);
    std::memcpy(data.data() + header, "OrbShdr\0", 8);
    std::memcpy(data.data() + header + 8, &bits, sizeof(bits));
    std::memcpy(data.data() + header + 16, &hash, sizeof(hash));
    if (code_at != nullptr) {
        *code_at = code;
    }
    return data;
}

void TestParse() {
    u64 code_at = 0;
    const std::vector<u8> data = ProgramBuffer(0x0123456789abcdefull, 1, 16, 8, 0x100, &code_at);
    const auto program = BbShaderScan::ParseProgram(data, 0x100);
    Check(program.has_value(), "a valid block is parsed");
    if (program) {
        Check(program->hash == 0x0123456789abcdefull, "hash comes from the block");
        Check(program->type == 1, "type comes from the block");
        Check(program->length == 16, "length comes from the block");
        Check(program->code_offset == code_at, "code start is found through the leading mov");
        Check(program->header_offset == 0x100, "header offset is the block's");
    }

    // The block without the leading s_mov_b32 vcc_hi cannot be located: not a program.
    u64 no_mov_code = 0;
    std::vector<u8> no_mov = ProgramBuffer(7, 0, 16, 8, 0x100, &no_mov_code);
    std::memset(no_mov.data() + no_mov_code, 0, 8);
    Check(!BbShaderScan::ParseProgram(no_mov, 0x100).has_value(), "a block with no code start is rejected");

    // A text occurrence ("OrbShdr" in a string) has no valid size or code.
    std::vector<u8> text(0x100, 'x');
    std::memcpy(text.data() + 0x80, "OrbShdr", 7);
    Check(!BbShaderScan::ParseProgram(text, 0x80).has_value(), "a signature in text is rejected");

    // Length must be a multiple of four and fit before the block.
    std::vector<u8> misaligned = ProgramBuffer(1, 0, 16, 8, 0x100);
    u32 bits = (16 + 2) << 8;
    std::memcpy(misaligned.data() + 0x108, &bits, sizeof(bits));
    Check(!BbShaderScan::ParseProgram(misaligned, 0x100).has_value(), "a misaligned length is rejected");
}

void TestScanBuffer() {
    std::vector<u8> data(0x800);
    const std::vector<u8> first = ProgramBuffer(0x11, 0, 16, 8, 0x100);
    const std::vector<u8> second = ProgramBuffer(0x22, 4, 8, 0, 0x100);
    std::memcpy(data.data(), first.data(), first.size());
    std::memcpy(data.data() + 0x200, second.data(), second.size());
    std::vector<BbShaderScan::Program> programs;
    BbShaderScan::ScanBuffer(data, programs);
    Check(programs.size() == 2, "both blocks of a buffer are found");
    if (programs.size() == 2) {
        Check(programs[0].hash == 0x11 && programs[0].header_offset == 0x100, "first block");
        Check(programs[1].hash == 0x22 && programs[1].header_offset == 0x300, "second block");
    }

    // A block's code may follow up to 1 KiB of padding, but not farther (FindBinaryInfo's limit).
    const std::vector<u8> padded = ProgramBuffer(0x33, 0, 16, 1024, 0x500);
    Check(BbShaderScan::ParseProgram(padded, 0x500).has_value(), "padding up to 1 KiB is followed");
    const std::vector<u8> too_far = ProgramBuffer(0x44, 0, 16, 1032, 0x500);
    Check(!BbShaderScan::ParseProgram(too_far, 0x500).has_value(), "padding past 1 KiB is not");

    std::vector<u8> short_block(10);
    std::memcpy(short_block.data(), "OrbShdr", 7);
    Check(!BbShaderScan::ParseProgram(short_block, 0).has_value(), "a short block is rejected");
    Check(!BbShaderScan::ParseProgram(padded, padded.size() + 1).has_value(), "an offset past the buffer is rejected");
}

void TestStages() {
    // The mapping was checked against the caches' HwStage/SwStage (all matched programs of the
    // three games' caches): 0 PS, 1 VS, 2 ES, 3 LS, 4 CS, 5 GS, 7 HS, 8 DS.
    Check(std::strcmp(BbShaderScan::StageName(0), "ps") == 0, "type 0 is ps");
    Check(std::strcmp(BbShaderScan::StageName(1), "vs") == 0, "type 1 is vs");
    Check(std::strcmp(BbShaderScan::StageName(2), "es") == 0, "type 2 is es");
    Check(std::strcmp(BbShaderScan::StageName(3), "ls") == 0, "type 3 is ls");
    Check(std::strcmp(BbShaderScan::StageName(4), "cs") == 0, "type 4 is cs");
    Check(std::strcmp(BbShaderScan::StageName(5), "gs") == 0, "type 5 is gs");
    Check(std::strcmp(BbShaderScan::StageName(7), "hs") == 0, "type 7 is hs");
    Check(std::strcmp(BbShaderScan::StageName(8), "ds") == 0, "type 8 is ds");
    Check(std::strcmp(BbShaderScan::StageName(6), "unknown") == 0, "type 6 is unknown");
}

void TestDcx() {
    std::array<u8, 64> payload;
    for (size_t i = 0; i < payload.size(); ++i) {
        payload[i] = u8(i);
    }
    mz_ulong packed = mz_compressBound(mz_ulong(payload.size()));
    std::vector<u8> stream(packed);
    Check(mz_compress(stream.data(), &packed, payload.data(), payload.size()) == MZ_OK,
          "zlib compression for the fixture");
    stream.resize(packed);

    std::vector<u8> dcx(0x38 + stream.size(), 0);
    std::memcpy(dcx.data(), "DCX\0", 4);
    std::memcpy(dcx.data() + 0x18, "DCS\0", 4);
    dcx[0x1c] = 0;
    dcx[0x1d] = 0;
    dcx[0x1e] = 0;
    dcx[0x1f] = u8(payload.size());
    std::memcpy(dcx.data() + 0x24, "DCP\0DFLT", 8);
    std::memcpy(dcx.data() + 0x30, "DCA\0", 4);
    std::memcpy(dcx.data() + 0x38, stream.data(), stream.size());

    std::vector<u8> inflated;
    Check(BbShaderScan::InflateDcx(dcx, inflated), "a DCX is inflated");
    Check(inflated.size() == payload.size(), "the DCX size is the declared one");
    if (inflated.size() == payload.size()) {
        Check(std::memcmp(inflated.data(), payload.data(), payload.size()) == 0, "the DCX payload");
    }

    std::vector<u8> other(64, 0);
    std::memcpy(other.data(), "not a DCX", 9);
    Check(!BbShaderScan::InflateDcx(other, inflated), "a non-DCX is rejected");
    Check(inflated.empty(), "a failed inflate leaves no data");
}

void TestDflt() {
    auto raw_deflate = [](std::span<const u8> data, int level, int strategy) {
        mz_stream stream{};
        Check(mz_deflateInit2(&stream, level, MZ_DEFLATED, -15, 9, strategy) == MZ_OK,
              "raw deflate init");
        std::vector<u8> out(mz_deflateBound(&stream, mz_ulong(data.size())) + 64);
        stream.next_in = const_cast<u8*>(data.data());
        stream.avail_in = mz_uint(data.size());
        stream.next_out = out.data();
        stream.avail_out = mz_uint(out.size());
        const int result = mz_deflate(&stream, MZ_FINISH);
        Check(result == MZ_STREAM_END, "raw deflate finish");
        out.resize(stream.total_out);
        mz_deflateEnd(&stream);
        return out;
    };

    std::vector<u8> payload;
    std::vector<u8> dynamic;
    for (const size_t size : {1024u, 2048u, 4096u, 8192u, 16384u}) {
        payload.resize(size);
        for (size_t i = 0; i < size; ++i) {
            payload[i] = u8((i * 131 + (i >> 5) * 17) & 0xff);
        }
        std::vector<u8> stream = raw_deflate(payload, 9, MZ_DEFAULT_STRATEGY);
        if (!stream.empty() && (stream[0] & 1) != 0 && ((stream[0] >> 1) & 3) == 2) {
            dynamic = std::move(stream);
            break;
        }
    }
    Check(!dynamic.empty(), "a single dynamic deflate block for the DFLT fixture");
    if (!dynamic.empty()) {
        dynamic[0] = u8(dynamic[0] & ~4u); // TT block type: dynamic is 0, not 2
        std::vector<u8> out(payload.size());
        Check(BbShaderScan::InflateDflt(dynamic, out), "TT DFLT dynamic block is inflated");
        Check(out == payload, "TT DFLT dynamic payload");
    }

    std::vector<u8> fixed_payload(1024);
    for (size_t i = 0; i < fixed_payload.size(); ++i) {
        fixed_payload[i] = u8((i * 37 + (i >> 4) * 13) & 0xff);
    }
    std::vector<u8> fixed = raw_deflate(fixed_payload, 9, MZ_FIXED);
    Check(!fixed.empty() && ((fixed[0] >> 1) & 3) == 1, "a fixed deflate block for the fixture");
    if (!fixed.empty()) {
        std::vector<u8> out(fixed_payload.size());
        Check(BbShaderScan::InflateDflt(fixed, out), "TT DFLT fixed block is inflated");
        Check(out == fixed_payload, "TT DFLT fixed payload");
    }

    std::vector<u8> stored_payload(300);
    for (size_t i = 0; i < stored_payload.size(); ++i) {
        stored_payload[i] = u8((i * 11 + 5) & 0xff);
    }
    std::vector<u8> stored = raw_deflate(stored_payload, 0, MZ_DEFAULT_STRATEGY);
    Check(!stored.empty() && ((stored[0] >> 1) & 3) == 0 && (stored[0] & 1) != 0,
          "a stored deflate block for the fixture");
    if (!stored.empty()) {
        stored[0] = u8((stored[0] & ~6u) | 4u); // TT block type: stored is 2
        std::vector<u8> out(stored_payload.size());
        Check(BbShaderScan::InflateDflt(stored, out), "TT DFLT stored block is inflated");
        Check(out == stored_payload, "TT DFLT stored payload");
    }

    std::vector<u8> damaged = dynamic;
    if (!damaged.empty()) {
        damaged.resize(damaged.size() / 2);
        std::vector<u8> out(payload.size());
        Check(!BbShaderScan::InflateDflt(damaged, out), "a truncated DFLT stream is rejected");
    }
}

void TestPsarc() {
    std::vector<u8> payload(300);
    for (size_t i = 0; i < payload.size(); ++i) {
        payload[i] = u8((i * 29 + 7) & 0xff);
    }
    mz_ulong packed_size = mz_compressBound(mz_ulong(payload.size()));
    std::vector<u8> packed(packed_size);
    Check(mz_compress(packed.data(), &packed_size, payload.data(), payload.size()) == MZ_OK,
          "zlib compression for the PSARC fixture");
    packed.resize(packed_size);
    Check(packed.size() < payload.size(), "the PSARC fixture is actually compressed");

    const std::string manifest = "/shader.bin\n";
    constexpr u32 EntrySize = 0x1e;
    constexpr u32 Count = 2;
    constexpr u32 BlockSize = 0x1000;
    const u32 toc_length = 0x20 + Count * EntrySize + Count * 2;
    const u32 manifest_at = toc_length;
    const u32 payload_at = manifest_at + u32(manifest.size());
    std::vector<u8> archive(payload_at + packed.size(), 0);
    const auto put32 = [&](size_t at, u32 value) {
        archive[at] = u8(value >> 24);
        archive[at + 1] = u8(value >> 16);
        archive[at + 2] = u8(value >> 8);
        archive[at + 3] = u8(value);
    };
    const auto put40 = [&](size_t at, u64 value) {
        for (int i = 4; i >= 0; --i) {
            archive[at + size_t(i)] = u8(value);
            value >>= 8;
        }
    };
    std::memcpy(archive.data(), "PSAR", 4);
    archive[4] = 0;
    archive[5] = 1;
    archive[6] = 0;
    archive[7] = 4;
    std::memcpy(archive.data() + 8, "zlib", 4);
    put32(0x0c, toc_length);
    put32(0x10, EntrySize);
    put32(0x14, Count);
    put32(0x18, BlockSize);
    put32(0x1c, 0);
    // Entry 0: the manifest, one raw block.
    put32(0x20 + 16, 0);
    put40(0x20 + 20, manifest.size());
    put40(0x20 + 25, manifest_at);
    // Entry 1: the shader payload, one zlib block.
    put32(0x20 + EntrySize + 16, 1);
    put40(0x20 + EntrySize + 20, payload.size());
    put40(0x20 + EntrySize + 25, payload_at);
    const size_t table = 0x20 + Count * EntrySize;
    archive[table] = u8(manifest.size() >> 8);
    archive[table + 1] = u8(manifest.size());
    archive[table + 2] = u8(packed.size() >> 8);
    archive[table + 3] = u8(packed.size());
    std::memcpy(archive.data() + manifest_at, manifest.data(), manifest.size());
    std::memcpy(archive.data() + payload_at, packed.data(), packed.size());

    std::string seen_name;
    std::vector<u8> seen_data;
    BbShaderScan::PsarcStats stats;
    std::string error;
    const bool ok = BbShaderScan::ReadPsarc(
        archive,
        [&](std::string_view name, std::span<const u8> data, u64 base, u64 ignore_before) {
            seen_name = name;
            seen_data.assign(data.begin(), data.end());
            Check(base == 0 && ignore_before == 0, "a PSARC entry has no window");
        },
        stats, &error);
    Check(ok, "a synthetic PSARC is read");
    Check(seen_name == "shader.bin", "the PSARC manifest names the entry");
    Check(seen_data == payload, "the PSARC entry is inflated");

    archive[0] = 'X';
    Check(!BbShaderScan::ReadPsarc(archive, {}, stats, &error), "a non-PSARC is rejected");
}

std::vector<u8> TtChunk(std::span<const u8> payload) {
    mz_stream stream{};
    Check(mz_deflateInit2(&stream, MZ_BEST_COMPRESSION, MZ_DEFLATED, -15, 9, MZ_FIXED) == MZ_OK,
          "TT fixture deflate init");
    std::vector<u8> compressed(mz_deflateBound(&stream, mz_ulong(payload.size())) + 64);
    stream.next_in = const_cast<u8*>(payload.data());
    stream.avail_in = mz_uint(payload.size());
    stream.next_out = compressed.data();
    stream.avail_out = mz_uint(compressed.size());
    const int result = mz_deflate(&stream, MZ_FINISH);
    Check(result == MZ_STREAM_END, "TT fixture deflate finish");
    compressed.resize(stream.total_out);
    mz_deflateEnd(&stream);
    Check(!compressed.empty() && ((compressed[0] >> 1) & 3) == 1,
          "the TT fixture uses a fixed Huffman block");
    std::vector<u8> chunk(12 + compressed.size());
    std::memcpy(chunk.data(), "DFLT", 4);
    const u32 compressed_size = u32(compressed.size());
    const u32 size = u32(payload.size());
    std::memcpy(chunk.data() + 4, &compressed_size, 4);
    std::memcpy(chunk.data() + 8, &size, 4);
    std::memcpy(chunk.data() + 12, compressed.data(), compressed.size());
    return chunk;
}

void TestTt() {
    std::vector<u8> payload(1024);
    for (size_t i = 0; i < payload.size(); ++i) {
        payload[i] = u8((i * 53 + (i >> 3) * 19) & 0xff);
    }
    const std::vector<u8> chunk = TtChunk(payload);
    constexpr u64 DataAt = 0x40;
    std::vector<u8> dat(DataAt + chunk.size(), 0);
    std::memcpy(dat.data() + DataAt, chunk.data(), chunk.size());

    std::vector<u8> old_hdr(12 + 16, 0);
    const s32 old_type = -7;
    const u32 one = 1;
    const u32 offset_high = u32(DataAt >> 8);
    const u32 compressed_size = u32(chunk.size());
    const u32 size = u32(payload.size());
    std::memcpy(old_hdr.data() + 4, &old_type, 4);
    std::memcpy(old_hdr.data() + 8, &one, 4);
    std::memcpy(old_hdr.data() + 12, &offset_high, 4);
    std::memcpy(old_hdr.data() + 16, &compressed_size, 4);
    std::memcpy(old_hdr.data() + 20, &size, 4);
    old_hdr[27] = u8(DataAt & 0xff);

    std::vector<BbShaderScan::TtEntry> entries;
    bool new_format = false;
    std::string error;
    Check(BbShaderScan::ParseTtHeader(old_hdr, entries, new_format, &error),
          "an old TT header is parsed");
    Check(!new_format && entries.size() == 1, "old TT header has one entry");
    if (entries.size() == 1) {
        Check(entries[0].offset == DataAt, "old TT entry offset");
        Check(entries[0].compressed_size == chunk.size(), "old TT compressed size");
        Check(entries[0].size == payload.size(), "old TT uncompressed size");
    }

    const auto temp = std::filesystem::temp_directory_path();
    const auto hdr_path = temp / "bbport-shader-tt-test.hdr";
    const auto dat_path = temp / "bbport-shader-tt-test.dat";
    {
        std::ofstream hdr_file(hdr_path, std::ios::binary);
        hdr_file.write(reinterpret_cast<const char*>(old_hdr.data()), std::streamsize(old_hdr.size()));
        std::ofstream dat_file(dat_path, std::ios::binary);
        dat_file.write(reinterpret_cast<const char*>(dat.data()), std::streamsize(dat.size()));
    }
    std::vector<u8> seen;
    BbShaderScan::TtStats stats;
    Check(BbShaderScan::ScanTtArchive(
              hdr_path, dat_path, "test", 
              [&](std::string_view, std::span<const u8> data, u64 base, u64 ignore_before) {
                  Check(base == 0 && ignore_before == 0, "the TT fixture is one window");
                  seen.assign(data.begin(), data.end());
              },
              stats, &error),
          "a synthetic old TT archive is scanned");
    Check(seen == payload, "the TT DFLT payload is inflated");

    // The .CC4/0TAD layout: an empty names block and one 16-byte file entry.
    std::vector<u8> new_hdr(0x3c, 0);
    const auto put32 = [&](size_t at, u32 value) {
        new_hdr[at] = u8(value >> 24);
        new_hdr[at + 1] = u8(value >> 16);
        new_hdr[at + 2] = u8(value >> 8);
        new_hdr[at + 3] = u8(value);
    };
    put32(0, 0x3c);
    std::memcpy(new_hdr.data() + 4, ".CC4", 4);
    std::memcpy(new_hdr.data() + 8, "0TAD", 4);
    put32(0x0c, u32(-11));
    put32(0x10, 2); // format version: 12-byte name entries
    put32(0x14, 1);
    put32(0x18, 0);
    put32(0x1c, 0);
    // 0x20: empty names block, then the 4-byte dummy, then the table header.
    const size_t table = 0x24;
    put32(table, u32(-11));
    put32(table + 4, 1);
    const size_t entry_at = table + 8;
    for (int i = 7; i >= 0; --i) {
        new_hdr[entry_at + size_t(7 - i)] = u8(DataAt >> (8 * i));
    }
    put32(entry_at + 8, compressed_size);
    put32(entry_at + 12, size);
    Check(BbShaderScan::ParseTtHeader(new_hdr, entries, new_format, &error),
          "a .CC4 TT header is parsed");
    Check(new_format && entries.size() == 1, "the .CC4 header has one entry");
    if (entries.size() == 1) {
        Check(entries[0].offset == DataAt, ".CC4 entry offset");
        Check(entries[0].compressed_size == chunk.size(), ".CC4 compressed size");
        Check(entries[0].size == payload.size(), ".CC4 uncompressed size");
    }
    {
        std::ofstream hdr_file(hdr_path, std::ios::binary);
        hdr_file.write(reinterpret_cast<const char*>(new_hdr.data()), std::streamsize(new_hdr.size()));
    }
    seen.clear();
    Check(BbShaderScan::ScanTtArchive(
              hdr_path, dat_path, "test",
              [&](std::string_view, std::span<const u8> data, u64, u64) {
                  seen.assign(data.begin(), data.end());
              },
              stats, &error),
          "a synthetic .CC4 TT archive is scanned");
    Check(seen == payload, "the .CC4 DFLT payload is inflated");

    // TYPE_BOH == -10 uses a 32-bit offset and no trailing packed byte: offset + zsize + size.
    std::vector<u8> ten_hdr(0x38, 0);
    const auto put32_ten = [&](size_t at, u32 value) {
        ten_hdr[at] = u8(value >> 24);
        ten_hdr[at + 1] = u8(value >> 16);
        ten_hdr[at + 2] = u8(value >> 8);
        ten_hdr[at + 3] = u8(value);
    };
    put32_ten(0, 0x38);
    std::memcpy(ten_hdr.data() + 4, ".CC4", 4);
    std::memcpy(ten_hdr.data() + 8, "0TAD", 4);
    put32_ten(0x0c, u32(-10));
    put32_ten(0x10, 2);
    put32_ten(0x14, 1);
    put32_ten(0x18, 0);
    put32_ten(0x1c, 0);
    put32_ten(0x24, u32(-10));
    put32_ten(0x28, 1);
    put32_ten(0x2c, u32(DataAt));
    put32_ten(0x30, compressed_size);
    put32_ten(0x34, size);
    Check(BbShaderScan::ParseTtHeader(ten_hdr, entries, new_format, &error),
          "a TYPE_BOH -10 header is parsed");
    Check(new_format && entries.size() == 1 && entries[0].offset == DataAt &&
              entries[0].compressed_size == compressed_size && entries[0].size == size,
          "the -10 entry uses a 32-bit offset and no packed byte");

    const std::vector<u8> empty_hdr(12, 0);
    Check(!BbShaderScan::ParseTtHeader(empty_hdr, entries, new_format, &error),
          "an empty old TT header is rejected");

    std::error_code ec;
    std::filesystem::remove(hdr_path, ec);
    std::filesystem::remove(dat_path, ec);
}

} // namespace

int main() {
    TestParse();
    TestScanBuffer();
    TestStages();
    TestDcx();
    TestDflt();
    TestPsarc();
    TestTt();
    if (failures != 0) {
        std::fprintf(stderr, "%d shader-scan checks failed\n", failures);
        return 1;
    }
    std::printf("shader-scan-test: PASS\n");
    return 0;
}
