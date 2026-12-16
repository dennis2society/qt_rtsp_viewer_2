#include "streamprobe.h"

#include <QCoreApplication>
#include <QFile>
#include <QMetaObject>

#ifdef HAVE_FFMPEG
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/error.h>
#include <libavutil/time.h>
}
#else
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcess>
#include <QTimer>
#endif

namespace
{
double parseRate(int num, int den)
{
    if (num <= 0 || den <= 0)
        return 0.0;
    const double fps = static_cast<double>(num) / den;
    return (fps > 0.0 && fps <= 240.0) ? fps : 0.0;
}
} // namespace

StreamProbe::StreamProbe(QObject *parent)
    : QObject(parent)
{
}

#ifdef HAVE_FFMPEG
namespace
{
struct InterruptState {
    const std::atomic<bool> *stop;
    int64_t deadlineUs;
};

int interruptCallback(void *opaque)
{
    auto *s = static_cast<InterruptState *>(opaque);
    return s->stop->load() || av_gettime_relative() > s->deadlineUs;
}

QString avErrorString(int err)
{
    char buf[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(err, buf, sizeof(buf));
    return QString::fromUtf8(buf);
}

QString probeBlocking(const QString &url, int timeoutMs, const std::atomic<bool> &stop, VideoFormat &fmt)
{
    InterruptState state{&stop, av_gettime_relative() + static_cast<int64_t>(timeoutMs) * 1000};
    AVFormatContext *ctx = avformat_alloc_context();
    if (!ctx)
        return QStringLiteral("Out of memory");
    ctx->interrupt_callback.callback = interruptCallback;
    ctx->interrupt_callback.opaque = &state;

    AVDictionary *opts = nullptr;
    av_dict_set(&opts, "rtsp_transport", "tcp", 0);
    av_dict_set(&opts, "timeout", QByteArray::number(static_cast<qint64>(timeoutMs) * 1000).constData(), 0);
    av_dict_set(&opts, "analyzeduration", "3000000", 0);
    av_dict_set(&opts, "probesize", "4000000", 0);

    int ret = avformat_open_input(&ctx, url.toUtf8().constData(), nullptr, &opts);
    av_dict_free(&opts);
    if (ret < 0)
        return avErrorString(ret); // ctx is freed by avformat_open_input on failure

    QString error;
    ret = avformat_find_stream_info(ctx, nullptr);
    const int idx = (ret >= 0) ? av_find_best_stream(ctx, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0) : ret;
    if (idx < 0) {
        error = (ret < 0) ? avErrorString(ret) : QStringLiteral("No video track");
    } else {
        const AVStream *st = ctx->streams[idx];
        fmt.codec = MediaInfo::normaliseCodec(QString::fromLatin1(avcodec_get_name(st->codecpar->codec_id)));
        fmt.width = st->codecpar->width;
        fmt.height = st->codecpar->height;
        // avg_frame_rate is measured; r_frame_rate comes from SPS timing info, which some cameras get wrong.
        fmt.fps = parseRate(st->avg_frame_rate.num, st->avg_frame_rate.den);
        if (fmt.fps <= 0.0)
            fmt.fps = parseRate(st->r_frame_rate.num, st->r_frame_rate.den);
        if (st->codecpar->bit_rate > 0)
            fmt.bitrateKbps = static_cast<int>(st->codecpar->bit_rate / 1000);
    }
    avformat_close_input(&ctx);
    return error;
}
} // namespace

StreamProbe::~StreamProbe()
{
    m_stop = true; // interrupt callback makes blocking I/O return promptly
    if (m_thread.joinable())
        m_thread.join();
}

void StreamProbe::start(const QString &url, int timeoutMs)
{
    m_thread = std::thread([this, url, timeoutMs]() {
        VideoFormat fmt;
        const QString error = probeBlocking(url, timeoutMs, m_stop, fmt);
        if (m_stop)
            return; // destructor is waiting; nobody to report to
        QMetaObject::invokeMethod(
            this,
            [this, fmt, error]() {
                emit finished(fmt, error);
            },
            Qt::QueuedConnection);
    });
}

#else // !HAVE_FFMPEG

StreamProbe::~StreamProbe()
{
    if (m_process) {
        m_process->disconnect(this);
        m_process->kill();
        m_process->waitForFinished(1000);
    }
}

void StreamProbe::start(const QString &url, int timeoutMs)
{
    const QString appDir = QCoreApplication::applicationDirPath();
#ifdef Q_OS_WIN
    const QString local = appDir + QStringLiteral("/ffprobe.exe");
#else
    const QString local = appDir + QStringLiteral("/ffprobe");
#endif
    const QString program = QFile::exists(local) ? local : QStringLiteral("ffprobe");

    m_process = new QProcess(this);
    auto *killTimer = new QTimer(m_process);
    killTimer->setSingleShot(true);
    connect(killTimer, &QTimer::timeout, m_process, &QProcess::kill);

    connect(m_process, &QProcess::errorOccurred, this, [this](QProcess::ProcessError err) {
        if (err == QProcess::FailedToStart)
            emit finished({}, QStringLiteral("ffprobe not found"));
    });
    connect(m_process, &QProcess::finished, this, [this](int exitCode, QProcess::ExitStatus status) {
        VideoFormat fmt;
        if (status != QProcess::NormalExit || exitCode != 0) {
            const QString err = QString::fromUtf8(m_process->readAllStandardError()).trimmed().section(QLatin1Char('\n'), -1);
            emit finished(fmt, err.isEmpty() ? QStringLiteral("ffprobe failed or timed out") : err);
            return;
        }
        const QJsonArray streams = QJsonDocument::fromJson(m_process->readAllStandardOutput()).object().value(QStringLiteral("streams")).toArray();
        if (streams.isEmpty()) {
            emit finished(fmt, QStringLiteral("No video track"));
            return;
        }
        const QJsonObject s = streams.first().toObject();
        auto rate = [&](const QString &key) {
            const QStringList nd = s.value(key).toString().split(QLatin1Char('/'));
            return nd.size() == 2 ? parseRate(nd.at(0).toInt(), nd.at(1).toInt()) : 0.0;
        };
        fmt.codec = MediaInfo::normaliseCodec(s.value(QStringLiteral("codec_name")).toString());
        fmt.width = s.value(QStringLiteral("width")).toInt();
        fmt.height = s.value(QStringLiteral("height")).toInt();
        fmt.fps = rate(QStringLiteral("avg_frame_rate"));
        if (fmt.fps <= 0.0)
            fmt.fps = rate(QStringLiteral("r_frame_rate"));
        emit finished(fmt, QString());
    });

    const QStringList args = {QStringLiteral("-v"),
                              QStringLiteral("error"),
                              QStringLiteral("-rtsp_transport"),
                              QStringLiteral("tcp"),
                              QStringLiteral("-timeout"),
                              QString::number(static_cast<qint64>(timeoutMs) * 1000),
                              QStringLiteral("-select_streams"),
                              QStringLiteral("v:0"),
                              QStringLiteral("-show_entries"),
                              QStringLiteral("stream=codec_name,width,height,avg_frame_rate,r_frame_rate"),
                              QStringLiteral("-of"),
                              QStringLiteral("json"),
                              url};
    m_process->start(program, args);
    killTimer->start(timeoutMs + 5000);
}
#endif
