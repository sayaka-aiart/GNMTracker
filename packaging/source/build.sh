#!/usr/bin/env bash
set -e
export PATH="$PWD/usr/bin:$PWD/nasm-2.16.03:$PATH:/usr/bin"
export MSYS2_ARG_CONV_EXCL="-Fo;-Fe;-Fd;-I/;-OUT:;/nologo;/usr/;-LIBPATH:"
cd ffmpeg-9.1
which cl link nasm make
if [ ! -s ffbuild/config.mak ]; then
  ./configure --toolchain=msvc --arch=x86_64 --target-os=win64 --enable-shared --disable-static --disable-autodetect --disable-gpl --disable-nonfree --disable-version3 --disable-programs --disable-doc --disable-network --disable-debug --disable-everything --enable-protocol=file --enable-indev=dshow --enable-demuxer=mov,matroska,avi,flv,asf,mpegps,mpegts,mjpeg,h264,hevc,rawvideo,ivf,ogg,apng,gif --enable-parser=h264,hevc,mjpeg,mpeg4video,mpegvideo,vp8,vp9,av1,vc1 --enable-decoder=h264,hevc,vp8,vp9,mjpeg,mjpegb,mpeg1video,mpeg2video,mpeg4,msmpeg4v3,wmv1,wmv2,wmv3,vc1,rawvideo,prores,dnxhd,huffyuv,ffv1,theora,flv,gif,av1 --enable-filter=scale,format,transpose,hflip,vflip,buffer,buffersink,abuffer,abuffersink,aresample,aformat --enable-muxer=null --enable-encoder=rawvideo
fi
make -j12
